# Blind spots of the training generator: report

Real tables that the training generator does not make, found with
classifiers, and the changes to the generator that close the gap. Branch
`feature/generator-blind-spots`. The numbering of trials starts again at #1 on
2026-12-01 (afternoon), with a fixed measure and a wider mandate.

## The goal and the mandate

A classifier should find it hard to tell held-out real tables from generated
ones: the 95th percentile of its probability that a held-out real table is
real should come down from about 0.997 to somewhere between 0.60 and 0.75.
Changes may add, shift distributions strongly, or remove what demonstrably
lets the classifier tell generated tables apart, trading some coverage for a
much better measure. Custom equations are allowed beside the causal model.

## The measure

Tools: `src/13_dataset_similarity/blind_spots.py` (sampling, descriptors),
`blind_spot_measure.py` (split, fit, analyze), `family_check.py` (the inner
loop for one kind of table). Results in `results/model/blind_spots/`; a trial
is `results/model/blind_spots/run_measure.sh NAME [SEED]` (default seed 11).

- **Real tables:** collection `real_v3` and the anomaly-free SKAB recording
  (24,155 tables with at least 512 rows), split once into halves by a hash of
  the table name: 12,077 for training, 12,078 held out. The split never
  changes.
- **Generated tables:** 50,000 drawn as a generation run draws them (with its
  thinned, aggregated and sign-inverted copies), seed 11. After leaving out
  tables under 512 rows, 40,000 are used for training and the rest (about
  8,500) are the synthetic test set, by a fixed permutation.
- **Models:** LightGBM and a random forest, each with one fixed seed, classes
  given equal total weight (so that 0.5 still means "cannot tell").
- **Descriptors:** of the outcome only, as float32: the 56 descriptors of
  `series_features.py` on the latest 512 points and on block means of the
  whole table, and seven of exact shapes; never the number of rows.
- **Reported** for both models (see the notes under the tables):
  P(real | real, held out), its mean and 95th percentile; P(real | generated,
  held out), its mean; the share of obviously generated tables; the AUC.
- **Decision:** averaged over the two models, a trial is kept when the mean
  falls and the 95th percentile does not rise, or when a clear synthetic
  giveaway disappears without the real side getting worse. "Does not rise"
  allows the measured noise: a rise of the averaged 95th percentile up to
  0.0005 counts as unchanged (from trial #7 on; it changes no earlier
  decision).
- **Analysis:** `analyze` gives permutation importance of the random forest
  and SHAP values of its 500 surest real and 500 surest synthetic tables.
  Before a trial, `family_check.py` compares one kind of generated table with
  the real tables it is meant to resemble (random forest AUC, descriptors).

## Background: the first phase

Twenty-four earlier trials (a smaller design: 15,000 to 25,000 generated
tables, 10,000 real for training, three classifier seeds) kept five changes:
coarse stored resolution with instrument noise (flicker), `setpoint_schedule`
(level lines, single steps, ramps; the fixed basic tables are now 0),
`program_cycle` (machine programs, long exact cycles), interpolated recording
(irregular readings joined by lines), and noisier programs with quiet rests at
the floor. Over two seeds each, the mean probability went from 0.8730
(original generator) to 0.8617; the 95th percentile stayed at about 0.997.
What that phase established:

- The confidence on real tables is mostly a matter of composition: dense
  clusters of one source (electricity with a 96-point day, 17% of the held-out
  tables; MDS with readings on a few levels, 24%; solar with a 144-point day;
  the hydraulic rig; MetroPT3). Additions of the right kind at a few hundred
  tables do not reach them. P(real) is about r/(r+g) for real and generated
  densities r and g: a 95th percentile of 0.75 needs generated tables at a
  third of the real density near nearly every real table.
- A change to about a tenth of the generated tables shifts the others: help
  for one source costs another (Tennessee Eastman and tablet compression rose
  with almost every change).
- Real tables have no missing values (they were cut from unbroken stretches);
  that is a property of the real set, not a blind spot.
- Shapes for the model's known weaknesses are now made by the causal model
  itself: per 6.5 million tables about 26,000 exactly flat outcomes, 22,000
  single steps, 4,000 exactly straight lines, 34,000 exact cycles of 500 to
  1,000 points.

## Baseline (the generator at the start of this phase)

| Model | P(real \| real) mean | P(real \| real) p95 | AUC | P(real \| generated) mean | Obviously generated |
|---|---|---|---|---|---|
| LightGBM | 0.8430 | 0.9959 | 0.9806 | 0.1145 | 19.7% |
| Random forest | 0.7571 | 0.9968 | 0.9746 | 0.1692 | 5.3% |

Notes for this and the trial table:

- **P(real | real)**: the classifier's probability that a table is real,
  over the 12,078 held-out real tables; mean and 95th percentile (p95). Lower
  is better: 0.5 would mean it cannot tell. The goal is a p95 of 0.60 to 0.75.
- **P(real | generated)**: the same probability over the held-out generated
  tables (about 8,500). Higher means the generated tables look more real.
- **Obviously generated**: the share of held-out generated tables with
  P(real) below 0.01, i.e. tables the classifier is practically certain are
  generated. Lower is better.
- **AUC**: how well the probability ranks held-out real above held-out
  generated tables (1.0 perfectly, 0.5 not at all).

The forest's analysis:

- **Surest synthetic tables:** given away by full-precision values. Every
  value of the window distinct (`distinct_share` 1.0), no reading equal to the
  previous one, no value grid, no exact repeats. 40% of the generated columns
  had no stored resolution and the others up to 20,000 levels; real records
  hold a median of about 160 levels (180 distinct values in 2,048 points).
- **Surest real tables:** electricity (387 of the 500) and solar (100): a
  96- or 144-point day, strong seasonality, most variance at mid frequencies,
  short spells above the mean, rough at the finest scale (permutation entropy
  0.97).
- **Permutation importance:** straight share, value grid, second-difference
  correlation, exact repeats, distinct values, flat share: how readings are
  stored comes first.

## Trials

P(real | real) for LightGBM (LGBM) and the random forest (RF); obviously
generated as LGBM / RF. Notes as under the baseline table.

| # | Change | LGBM mean | LGBM p95 | RF mean | RF p95 | Obviously generated | Kept |
|---|---|---|---|---|---|---|---|
| 0 | Baseline | 0.8430 | 0.9959 | 0.7571 | 0.9968 | 19.7% / 5.3% | |
| 1 | Stored resolution on 85% of columns, 6 to 5,000 levels | 0.8420 | 0.9966 | 0.7494 | 0.9961 | 16.6% / 1.0% | yes |
| 1 | Same, sample seed 12 (noise check) | 0.8422 | 0.9963 | 0.7489 | 0.9962 | 16.8% / 1.1% | |
| 2 | New pattern `metered_load` (weight 1.6) | 0.8396 | 0.9942 | 0.7431 | 0.9895 | 16.2% / 0.9% | yes |
| 3 | Stored values on decimal steps aligned to zero (half of stored columns) | 0.8339 | 0.9940 | 0.7416 | 0.9897 | 15.3% / 0.8% | yes |
| 4 | New pattern `coarse_reading` (weight 1.8) | 0.8313 | 0.9942 | 0.7382 | 0.9910 | 14.2% / 1.0% | no (p95 up) |
| 5 | #4 + new pattern `solar_power` (0.9) + broad families x0.7 | 0.8371 | 0.9938 | 0.7433 | 0.9884 | 17.8% / 1.8% | no (means up) |
| 6 | Broad x1.0, `metered_load` 2.2, `coarse_reading` 1.8, `solar_power` 0.9 | 0.8361 | 0.9941 | 0.7425 | 0.9880 | 16.8% / 1.4% | no (means up) |
| 7 | Noise profiles: exact 8%->3%, clean 40%->25%, moderate 18%->26%, noisy 8%->22% (on #3) | 0.8327 | 0.9944 | 0.7403 | 0.9901 | 14.1% / 0.7% | yes |
| 8 | Broad family weights tilted by their density ratio | 0.8303 | 0.9944 | 0.7383 | 0.9898 | 12.3% / 0.6% | yes |
| 9 | Second tilt (square root), noise profiles, lifecycle trends 35%->50%, multiplicative 22%->15% | 0.8284 | 0.9941 | 0.7375 | 0.9902 | 11.0% / 0.3% | yes |
| 10 | Parameter evidence: fewer missing values and sign-inverted copies, metered knots and 96-point days, long programs, pulse cycles | 0.8243 | 0.9937 | 0.7321 | 0.9898 | 7.9% / 0.2% | yes |
| 11 | Parameter evidence, second round (trend kinds, seasonal share, sensor bounds, episodes, daily loads down, ...) | 0.8214 | 0.9938 | 0.7288 | 0.9891 | 6.3% / 0.2% | yes |
| 12 | Third tilt: noise families, recording artifacts, removed rows, noise profiles, PID/staircases up, random walks/metered down | 0.8198 | 0.9935 | 0.7279 | 0.9893 | 6.3% / 0.2% | yes |
| 13 | `coarse_reading` again, at weight 0.9 | 0.8190 | 0.9939 | 0.7274 | 0.9908 | 5.8% / 0.3% | no (p95 up) |
| 14 | Finer day lengths in all calendars (96 and 144 up, 24 and 48 down) | 0.8187 | 0.9935 | 0.7281 | 0.9895 | 6.5% / 0.1% | no (no gain) |
| 15 | `solar_power` (reworked, weight 0.6) | 0.8206 | 0.9923 | 0.7298 | 0.9856 | 6.8% / 0.5% | yes (p95; see text) |
| 15b | Same, daily loads 0.6 to 0.3 | 0.8207 | 0.9922 | 0.7295 | 0.9858 | 7.3% / 0.4% | no (no difference) |
| 16 | `metered_load` 1.4 to 2.4 | 0.8232 | 0.9917 | 0.7299 | 0.9856 | 7.2% / 0.4% | no (mean up) |
| 17 | Parameter guide (redraws unpromising models before simulating) | 0.7993 | 0.9901 | 0.7078 | 0.9844 | 1.8% / 0.0% | yes |
| 18 | `empirical_profile` 2.0: parametric fits of real records (AR(3), slow wander) | 0.7985 | 0.9892 | 0.7057 | 0.9825 | 2.4% / 0.5% | replaced by #18b |
| 18b | `empirical_profile` as spectral surrogates of real records | 0.7869 | 0.9860 | 0.6989 | 0.9794 | 1.0% / 0.0% | yes |
| 19 | `empirical_profile` 2 to 5 | 0.7857 | 0.9863 | 0.7004 | 0.9810 | 1.2% / 0.0% | no (forest mean and p95 up) |
| 20 | Surrogates follow the record's steps and trend | 0.7855 | 0.9881 | 0.6982 | 0.9818 | 1.1% / 0.0% | no (p95 up) |
| 20b | Same, steps only for records without a cycle | 0.7836 | 0.9863 | 0.6963 | 0.9800 | 1.1% / 0.0% | yes |
| 21 | Guide retrained on #20b, judges surrogates too | 0.7812 | 0.9851 | 0.6970 | 0.9786 | 1.9% / 0.0% | yes |
| 22 | Surrogates of cyclic records take their values phase by phase | 0.7809 | 0.9850 | 0.6960 | 0.9780 | 2.4% / 0.0% | yes |
| 23 | Table lengths as in the real collection + per-cycle fits in the bank | 0.7838 | 0.9868 | 0.6986 | 0.9768 | 2.5% / 0.1% | no (means up) |
| 23a | Per-cycle fits alone | 0.7812 | 0.9859 | 0.6961 | 0.9782 | 1.9% / 0.1% | no (p95 up) |
| 23b | Table lengths alone (60% of the shorter tables 1,536 to 2,055 rows) | 0.7854 | 0.9871 | 0.6990 | 0.9775 | 2.1% / 0.0% | no (means up) |
| 23c | Lengths in the real shares (`row_ranges`) | 0.7861 | 0.9864 | 0.6985 | 0.9763 | 2.3% / 0.0% | no (means up) |
| 23d | Only the overfilled range (1,024 to 1,535) moved up | 0.7848 | 0.9861 | 0.6984 | 0.9770 | 2.4% / 0.0% | no (means up) |
| 24 | Guide retrained on #22 (round 3) | 0.7768 | 0.9858 | 0.6903 | 0.9785 | 1.1% / 0.0% | yes (user's decision; p95 +0.00065 on average) |

### #1 Stored resolution like real records (kept)

`RESOLUTION_PROBABILITY` 0.6 to 0.85, and a new setting `resolution_levels`
(`RESOLUTION_LEVELS = (6, 5000)` in the runner; it was 6 to 20,000). Checked
on 3,000 tables before the trial: distinct values in the latest 2,048 points
at the 10th, 25th, 50th, 75th and 90th percentiles 9, 21, 134, 808, 1,786
against 8, 19, 183, 744, 1,705 in the real tables (before: 10, 33, 493,
1,512, 2,041). Result: both means lower (averaged -0.0044), the 95th
percentile unchanged on average (+0.0007 LightGBM, -0.0007 forest), and the
share of obviously generated tables down from 5.3% to 1.0% for the forest.
Kept.

**Noise of the measure:** the same generator drawn with seeds 11 and 12 gives
means within 0.0005 and 95th percentiles within 0.0003 (LightGBM 0.8420 and
0.8422, forest 0.7494 and 0.7489). Changes of about 0.002 can be read.

### #2 Metered loads (kept)

Electricity (17% of the held-out tables) and solar made up all of the 500
surest real tables. A new pattern `metered_load`: a building's or a feeder's
load as an electricity meter records it. Days of common lengths (96 points,
15-minute metering, in about half of the tables; 24, 48, 144 or 288 in the
others), an occupied-day block or knotted profile repeated with little
change from day to day, optional rest days, a slow level drift, a
fluctuation that is a quick mean-reverting process with heavy-tailed changes
(AR(1) with memory 0.6 to 0.95, Student t innovations), partly larger by day
than by night, and the meter's own stored resolution of 30 to 300 levels (the
recording layer does not damp, interpolate or round it again).

Inner loop (`family_check.py`, a random forest between 600 of these tables
and the electricity tables of the training half): AUC 0.988 for the first
form, down to 0.944 after six rounds. What the rounds showed: white noise is
too rough and noise growing fully with the load too calm at night; a grid
over memory, white share and size of the fluctuation put the electricity
descriptors (correlation of successive changes -0.02, noise share 0.16,
turning rate 0.46) at memory 0.5 to 0.9 without white noise; a coarser meter
and days that differ less closed most of the rest. What remains is the day
length: every electricity table has a 96-point day.

Weight 1.6 (about 10% of the tables). Both means and both 95th percentiles
fell; the forest's 95th percentile by 0.0066, the first clear movement of
it. Electricity 0.927 to 0.898 (LightGBM), 0.876 to 0.808 (forest). Kept.

### #3 Decimal storage steps (kept)

Against MDS, generated tables differed in a floating-point detail: MDS
voltages and powers are whole numbers, exact in floating point, so their
4-point block means lie on a clean grid (`coarse_quantum_fit` 1); generated
values were grid points with an arbitrary step and offset, never exact, and
block means came apart by the last bits. A historian stores a value with a
fixed number of decimals: on a step of 1, 2, 2.5 or 5 x 10^m in recorded
units, aligned to zero. With whole-number steps the values are exact, as
real readings of 478 V are; with a step of 0.01 they are not, as 59.99 Hz is
not. New setting `decimal_step_probability` (0.5 of the stored columns, after
a first check with all of them gave clean whole-number grids in 45% of the
tables against 26% real; at 0.5: 34% against 26%, and short-window grids 72%
against 73%). The own-storage patterns (`metered_load`) now store their
reading on a decimal step in recorded units, in the causal model.

LightGBM mean 0.8396 to 0.8339, forest 0.7431 to 0.7416, 95th percentiles
unchanged on average; MDS 0.853 to 0.831 (LightGBM). Kept.

### #4 Coarse readings (not kept as such)

MDS (24% of the held-out tables) against the nearest existing family
(`held_value`, AUC 0.967): MDS readings are sticky, not noisy: 77% of the
points equal the previous one, about 7 levels in 512 points, a turning rate
of 0.10. A slowly varying quantity read by a coarse instrument: a voltage on
a 1 V step, a frequency on 0.01 Hz. New pattern `coarse_reading`: a
mean-reverting wander (time constant 30 to 3,000 points), sometimes setpoint
moves or a ramp, instrument noise of 0.02 to 0.6 stored steps in calm and busy
stretches, stored with 3 to 30 levels over its span by the pattern's own
instrument. Inner loop against MDS: AUC 0.978 to 0.961.

At weight 1.8: MDS 0.831 to 0.804 (LightGBM) and 0.752 to 0.715 (forest), both
means lower (0.8339 to 0.8313, 0.7416 to 0.7382), but the 95th percentiles
rose (+0.0002, +0.0013): electricity rose (0.900 to 0.906, 0.809 to 0.824).
Weight added on top dilutes everything else, the metered loads included.

### #5 Solar plants, and the broad families made rarer (not kept)

Solar alone fills most of the top 5% of the held-out real tables (about 480
tables at P(real) 0.99), so the 95th percentile cannot move until solar does.
New pattern `solar_power`: days of common lengths (144 points weighted
highest), broad flat-topped arcs over 30% to 55% of the day, clipping in 15%
of the plants, clear and overcast days, smooth cloud cover that swells and
passes with faster jitter under clouds only, nights at exactly zero, its own
fine storage. Own-storage readings now also skip the recording layer's sensor
faults (spikes had appeared on solar days). The inner loop stayed at AUC 1.0
even with 144-point days only (one farm of 498 tables can always be singled
out by 120 descriptors); the full measure decides.

To let the new families gain share without pushing each other out, the broad
families were made rarer (all older units and patterns x0.7; programs and
setpoints unchanged). Solar fell (0.988 to 0.972, 0.974 to 0.941) and with it
the forest's 95th percentile, but both means rose: NEATS, Kelmarsh, Tennessee
Eastman, tablet compression and batadal all rose. The broad families carry
the coverage of the smaller sources; they are not wasted mass. Wasted mass is
the 15% to 18% of generated tables that are obviously generated.

### #6 The families at weights that keep their shares (not kept)

The broad families back at full weight, the real-like families sized so that
none pushes another out (`metered_load` 2.2, `coarse_reading` 1.8,
`solar_power` 0.9). Solar and MDS fell, the small sources rose again, and the
LightGBM mean rose (0.8361 against 0.8339). Not kept.

What #4 to #6 show together: a family tuned against one source still
separates from it almost perfectly (inner-loop AUC 0.94 to 1.0), and a
quarter to half of its tables land where no real table is (obviously
generated: 46% of solar plants, 31% of metered loads, against 17% overall).
Each family adds a little density at its target and takes share from
everywhere else. A 95th percentile of 0.75 needs generated density at a third
of the real density next to nearly every real table, so about a third of all
generated tables would have to follow the real mixture closely at the
resolution of a 120-descriptor classifier. An acceptance test inside the
generator (as the annealing generator has) would do that by construction; it
was proposed to the user and not built.

### #7 Noise profiles (kept)

The surest synthetic tables are too smooth and too regular (higher
short-lag correlation, lower turning rate, permutation entropy and noise
share than real tables); 40% of the "exact" profile's tables were obviously
generated. Noise profiles: exact 8% to 3%, clean 40% to 25%, low 26% to 24%,
moderate 18% to 26%, noisy 8% to 22%. Both means fell (0.8339 to 0.8327,
0.7416 to 0.7403), obviously generated tables 15.3% to 14.1%; both 95th
percentiles +0.0004, inside the noise. Kept. The setpoints and exact programs
still make the noise-free shapes of the model's known weaknesses.

### A tilt by evidence

For a generated table, p/(1-p) with p = P(real | generated) estimates how much
more real than generated data lies there (the density ratio). Its mean per
choice of the generator (on trial #6's sample, both models averaged) says
which choices make real-looking tables (above 1) and which waste share:

| Up | Tilt | Down | Tilt |
|---|---|---|---|
| totalizer, counts | 1.9 | solar_power | 0.30 |
| setpoint_schedule | 1.6 | rotating_machine | 0.38 |
| pid, resource_use, interlock | 1.5 | metered_load | 0.57 |
| coupled_storage, held_value | 1.4 to 1.5 | daylight, random_walk | 0.6 |
| staircase, smooth_drift, duty_cycle | 1.2 to 1.3 | step_response, oscillation | 0.65 to 0.7 |
| noisy, exact profiles | 1.1 to 1.2 | linear, decelerating trends | 0.69 |

The mean favours the mean probability; the 95th percentile depends on the
densest clusters, which solar plants and metered loads reach although most
of their tables land elsewhere.

### #8 Broad families tilted by evidence (kept)

The broad families' weights multiplied by their tilt from the table above,
rounded (counts 0.5 to 0.9, resource use 0.5 to 0.75, held values 1.0 to 1.4,
PID 0.25 to 0.37, smooth drift 0.7 to 0.88, staircase 0.4 to 0.52, duty cycle
0.4 to 0.5, small units up; random walks 0.4 to 0.25, daylight 0.3 to 0.2,
daily loads 1.2 to 1.0, oscillations 0.2 to 0.14, rotating machines 0.1 to
0.05, step responses 0.15 to 0.1). The real-like `metered_load` and the
programs and setpoints were left as they were. Both means fell (0.8327 to
0.8303, 0.7403 to 0.7383), both 95th percentiles stayed, obviously generated
tables 14.1% to 12.3%. Kept. Nothing was removed; random walks and the other
reduced families are still drawn.

### #9 A second tilt (kept)

The density ratio again, on trial #8's sample, applied as its square root to
damp the step: counts x1.17, PID x1.11, smooth drift x1.10, held values x1.07,
resource use and staircases x1.05; rotating machines, daylight and stick-slip
x0.7, random walks x0.75, oscillations x0.77, interlocks, step responses and
daily loads about x0.85, relays, batches and duty cycles x0.92. Noise
profiles: clean 25% to 23%, moderate 26% to 28%. Trend kinds: the lifecycle
shapes had the highest ratios (level shifts 2.0, maintenance sawtooth 1.8,
onset 1.3, saturating 1.3) and accelerating, multiplicative and linear trends
the lowest (0.67 to 0.79): `LIFECYCLE_TREND_PROBABILITY` 0.35 to 0.5,
`MULTIPLICATIVE_TREND_PROBABILITY` 0.22 to 0.15. Means 0.8303 to 0.8284 and
0.7383 to 0.7375, 95th percentiles unchanged on average, obviously generated
12.3% to 11.0%. Kept.

### #10 Evidence from the parameters of each table (kept)

From trial #9 on, every sampled table records its unit's or pattern's
parameters. The density ratio p/(1-p) against each parameter, per family
(groups of at least 30 tables; 1 is the average):

- Tables with missing values: 0.4 to 0.5 in every family. The real tables
  have no gaps by construction; 15% of the generated ones had them.
- Sign-inverted copies: 0.64 to 0.75.
- Metered loads: 96-point days 1.01, other day lengths 0.23 to 0.43;
  knotted day profiles 1.21, the occupied-day block 0.37.
- Programs: shorter than 61 points 0.48, longer than 191 points 1.1 to 1.2.
- Plain causal-model outcomes: pulse-shaped cycles 1.98, other shapes 0.7 to
  0.9; linear, accelerating and decelerating trends 0.56 to 0.67, level
  shifts 1.81.

Changes, all reductions or shifts, nothing removed: missing values 15% to 6%
of the tables, sign-inverted copies 5% to 2%, metered loads with the
occupied-day block 60% to 25% and the 96-point day weight 5 to 8, programs
shorter than 60 points 25% to 10% (calendar lengths 15% to 10%), the pulse
cycle shape weight 2 to 4. Means 0.8284 to 0.8243 and 0.7375 to 0.7321, both
95th percentiles a little lower, obviously generated 11.0% to 7.9%. Kept.

Missing values matter for a model in use; 6% of the tables still have them.

### Where the 95th percentile comes from

The top 5% of the held-out real tables (about 604) by LightGBM on trial #9:
electricity 345, solar 148, hydraulic 88, the rest scattered; by the forest:
solar 214, hydraulic 156, electricity 152, MDS 54. But even with the four
largest clusters (solar, hydraulic, electricity, MetroPT3) taken out of the
held-out set altogether, the 95th percentile would only fall to 0.985
(LightGBM) and 0.971 (forest): every source has a tail of tables the
classifier is nearly sure of. A 95th percentile of 0.60 to 0.75 needs
generated tables near nearly every real table; hand-made families and
weight shifts lower the mean, but are unlikely to get there.

### #11 Parameter evidence, second round (kept)

On trial #10's sample: plain causal-model outcomes with pulse-shaped cycles
1.73 (others 0.6 to 0.8), without a cycle 1.05 against 0.64 to 0.81 with one
or two, with sensor bounds 2.4, with a process episode 1.6; broken (1.17),
logistic (1.47) and level-shift (1.74) trends against linear and
accelerating ones (0.64 to 0.66). Daily loads below average throughout
(0.66). Metered loads: 96-point days 0.82 against 0.31 to 0.54, the coarsest
meters (30 to 52 levels) 0.5. Smooth drifts with ramp-and-hold programs 1.71
against 0.97; resource use with few bursts 1.57; staircases 1.38, smooth
drift 1.28 and resource use 1.22 overall.

Changes: pulse cycle weight 4 to 8; `SEASONAL_TABLE_PROBABILITY` 0.4 to 0.3;
`SENSOR_BOUNDS_PROBABILITY` 0.05 to 0.12; `PROCESS_EPISODE_PROBABILITY`
0.025 to 0.05; a new setting `trend_kind_weights` (linear 0.3 to 0.2,
accelerating 0.15 to 0.1, broken 0.4 to 0.55); daily loads 0.86 to 0.6;
staircases x1.17, smooth drift x1.13, resource use x1.1, held values x1.07,
counts x0.93; metered loads' 96-point day weight 8 to 12 and meters of 50 to
400 levels; smooth drifts with a program 40% to 60%; resource use without
bursts 25% to 50%. Means 0.8243 to 0.8214 and 0.7321 to 0.7288, 95th
percentiles unchanged on average, obviously generated 7.9% to 6.3%. Kept.

### #12 A third tilt (kept)

On trial #11's sample, over all generated tables: the causal model's noise
families (normal 1.34, Weibull 1.25, skewed 1.22; Brownian 0.77, uniform
0.83), recording artifacts (recalibration 1.89, clipping 1.46, dropout 1.29;
deadband 0.82), removed rows 0.85, profiles clean 0.94 and low 0.92 against
moderate 1.05 and noisy 1.07; PID 1.43, staircases 1.26, metered loads 0.74,
random walks 0.71. Applied as square roots: `NOISE_WEIGHTS` normal 1.16,
Weibull 1.12, skewed 1.1, brown 0.88, uniform 0.91; `ARTIFACT_WEIGHTS`
recalibration 1.4, clip 2.4, dropout 1.15, deadband 1.35; removed rows 4% to
3%; profiles clean 22%, low 23%, moderate 29%, noisy 23%; PID x1.2,
staircases x1.12, random walks x0.84, relays x0.94, metered loads 1.6 to
1.4. Means 0.8214 to 0.8198 and 0.7288 to 0.7279, 95th percentiles unchanged
on average. Kept; the signals of a whole-generator tilt are now small.

### Speed

The user's constraint: the generator must stay about as fast as it was; a
gate that discards most drawn tables is not viable, so the acceptance test
is ruled out. Drawing 50,000 tables took 528 s at the baseline and 534 to
541 s in trials #1 to #11 (other jobs ran alongside): the changes cost about
1% to 2%.

### #13 Coarse readings at half weight (not kept)

MDS improved again (0.815 to 0.796 LightGBM, 0.731 to 0.711 forest) and both
means fell a little, but the forest's 95th percentile rose by 0.0015
(average +0.001, beyond the noise band): more coarse readings take share from
the region around electricity and solar, which sets the 95th percentile.

### #14 Finer day lengths (not kept)

Detected day lengths: 96 points in 14.9% of the real tables (electricity)
against 6.3% generated, 144 points 4.0% against 1.3% (solar), but 24 and 48
points in 0.1% of the real tables against 2.9% and 1.8% generated. All
calendars shifted towards finer days (patterns' calendar 24: 4 to 1.5,
48: 2 to 1, 96: 3 to 6, 144: 2 to 4, 288: 1 to 1.5; daylight and metered days
alike; the causal model's own calendar cycles too). Averaged mean -0.0004,
95th percentile +0.0001, electricity 0.887 to 0.886: no gain. The day length
alone is not what makes electricity recognisable (generated 96-point tables
were already judged generated).

### A cross-entropy tuner for a family (`family_tune.py`)

Ranges of a family's knobs (`operational_patterns.KNOBS`) moved towards the
quarter of drawn tables that a forest finds most like a real source, eight to
ten rounds of 800 tables, ranges shrinking at most a quarter per round. For
`metered_load` against electricity the AUC stayed at 0.92 to 0.94: the knobs
do not reach what sets electricity apart. For `solar_power` against solar it
stayed at 1.0. Looking at the values themselves helped more: real solar days
are rounded arcs with deep, smooth cloud dips; the generated clouds, a
first-order random cover, made jagged dips (all of the finest-scale noise,
0.14 against 0.04 real). A twice-smoothed cover fixed the finest scale, but
one farm of 959 tables at one geometry stays perfectly separable on its own.

### #15 Solar plants, reworked (kept as an exception)

`solar_power` with tuned ranges, rounded arcs and smooth clouds at weight
0.6. Solar 0.989 to 0.971 (LightGBM) and 0.978 to 0.944 (forest), both 95th
percentiles lower (0.9935 to 0.9923, 0.9893 to 0.9856), but both means a
little higher (+0.0008, +0.0019): the added weight dilutes everything else.
Taking the share from daily loads instead (#15b, daily loads 0.6 to 0.3)
changed nothing. Kept against the letter of the rule, as a stated judgement:
the user named the 95th percentile as the goal, solar is the one source that
pins it, and under the split by recording the 95th percentiles fall further
(0.9922 to 0.9909, 0.9856 to 0.9773) with the forest's mean unchanged.

### A second measure: real tables split by recording

The real tables were cut from consecutive pieces of the same recordings, and
the half split is by table, so nearly every held-out real table has a
sibling from the same recording in training; a classifier can recognise the
recording. Split instead by recording (source, stretch and channel: 7,865
recordings), a first check showed the hydraulic rig (17 recordings) falling
from 0.93 to 0.60 and solar staying at 0.99 (137 recordings); the numbers
below use the split built into `blind_spot_measure.py`. From
trial #15 on, `fit` reports this measure too; the table split stays the
primary one.

| Generator | LGBM mean | LGBM p95 | RF mean | RF p95 |
|---|---|---|---|---|
| Baseline, split by recording | 0.8246 | 0.9953 | 0.7335 | 0.9957 |
| #12, split by recording | 0.7951 | 0.9922 | 0.7039 | 0.9856 |
| #15, split by recording | 0.7978 | 0.9909 | 0.7043 | 0.9773 |

### #16 More metered loads (not kept)

After #15, electricity leads the top 5% of the held-out real tables
(LightGBM: 339 of 604), recognised by one regular daily rhythm in the coarse
view (correlation at a lag of 64 block means -0.24 for the surest tables,
+0.08 for typical generated ones; seasonal strength, mid-frequency power,
short spells above the mean). `metered_load` 1.4 to 2.4: electricity 0.889
to 0.880 and 0.802 to 0.781, but the LightGBM mean rose by 0.0026 and the
95th percentiles hardly moved. Weight shifts have about run their course for
the 95th percentile.

### A parameter guide (built for trial #17)

Drawing a causal model's parameters takes about 2.2 ms, simulating it about
56 ms (86 ms for a finished table). A guide that predicts from the parameters
alone how real the table will look can turn down unpromising draws before
they cost a simulation; this is not the annealing gate, which discards most
finished tables. `parameter_guide.py`: `model_vector` (family, profile, trend
kind, operation, volatility, topology, cycle shape, noise family, rows,
cycles, noise sizes, recording choices, 32 numeric parameters of the unit or
pattern) and `ParameterGuide` (a LightGBM regression; chance to keep =
clip(exp(strength x (prediction - centre)), floor, 1); the model is redrawn
otherwise). `guide_train.py` rebuilds every original table of a trial from
its seed, gives every generated table an out-of-fold P(real) (five folds
against the real training half), and fits the guide to its log-odds.

Trained on trial #15 (44,762 tables): out of fold, the guide's prediction
ranks the tables' realism with a Spearman correlation of 0.49 (R2 0.27); the
quarter it rates best has a mean P(real) of 0.234 against 0.140 overall.
Settings (`PARAMETER_GUIDE`, `GUIDE_STRENGTH` 1, `GUIDE_CENTRE` -1.71, the
guide's 90th percentile, `GUIDE_FLOOR` 0.1): the best tenth is always kept,
the median about half the time, nothing below a tenth of the time.
A table took 100 ms instead of 72 ms in a first timing of 80 tables; over
the 50,000 tables of trial #17 the draw took 591 s against about 535 s
before: about 10% slower.

### #17 The parameter guide (kept)

Both means fell by about 0.02, ten times the step of a weight tilt (0.8206
to 0.7993, 0.7298 to 0.7078), both 95th percentiles fell (0.9923 to 0.9901,
0.9856 to 0.9844), obviously generated tables 6.8% to 1.8%, and every source
improved. Split by recording: means 0.7978 to 0.7716 and 0.7043 to 0.6795,
95th percentiles 0.9909 to 0.9874 and 0.9773 to 0.9759. Kept. The guide
belongs to the generator it was trained on: after changes elsewhere it
should be trained again (`guide_train.py` on a fresh trial). The annealing
generator's main-generator share inherits the guide through the runner's
settings.

### #18 and #18b An empirical parameter bank (kept as #18b)

The step after the user's question whether something big is missing. All
earlier trials shaped hand-written priors (ranges, families, weights), and
every family tuned by hand stalled at an inner-loop AUC of 0.92 to 1.0: the
real tables are a specific mixture of installations, and a hand-written prior
is separable from it. #18 learns the priors from the real tables instead,
without copying them.

`src/13_dataset_similarity/empirical_bank.py` describes every real table in
the training half of *both* splits (by table and by recording), ETT left out:
5,988 entries, each a handful of numbers in standardised units. No series is
stored. The bank lives in `data/01_real_tables/real_v3/` (derived from
licensed data, not in git); without it the runner leaves the family out with
a warning, and the tests skip it.

#18 (parametric: cycle profile, cycle-to-cycle spread, slow wander, AR(3)
residual with its own innovation law and volatility clustering, floor):
means 0.7993 to 0.7985 and 0.7078 to 0.7057, its own tables looked *less*
real than the average generated table (0.128 against 0.16). The real tables
are far more regular at the coarse scale (coarse sample entropy, median 0.33
real against 0.88; short turning rate 0.20 against 0.41; rest at the floor,
90th percentile 0.47 against 0.02): an AR(3) after a 32-point moving mean
cannot carry long memory, and clipping at a floor is not resting at it.
Three entries also had an explosive AR fit (first run: non-finite tables).

#18b, spectral surrogates (the surrogate-data method of nonlinear physics):
each entry keeps the power spectrum of what remains after the cycle (64
log-spaced bands), its size, and 101 quantiles of the whole series. A new
series is white noise shaped by that spectrum (random phases), plus the
cycle profile phase-locked with its cycle-to-cycle spread, rank-mapped onto
the record's value distribution (90% of tables; spread jittered by about 5%),
stored at about the record's resolution, then the demand added (load gain
0 to 0.3; after the rank map, so earlier readings never depend on later
demand). It keeps memory at every scale, floors, plateaus, discrete levels
and skew, with fresh phases; 0.5 ms per series. The family is upright (a
sign flip would turn a floor into a ceiling) and the guide does not judge it
(it was not trained on it). About 13% of tables at weight 2.

Result: its tables score 0.198 (LightGBM) against 0.172 overall, second of
all families; the means fell 0.7993 to 0.7869 and 0.7078 to 0.6989, the 95th
percentiles 0.9901 to 0.9860 and 0.9844 to 0.9794, obviously generated 1.8%
to 1.0%. Split by recording, where no held-out recording contributed to the
bank: 0.7716 to 0.7620 and 0.6795 to 0.6705, 95th percentiles 0.9874 to
0.9842 and 0.9759 to 0.9704. The gain is not memorisation. Kept.

Also found while testing: `coarse_reading` (weight 0) took its noise step
from a range that included later demand, so earlier readings depended on
later demand; the step now comes from the unit's own range. The causality
test had not been in the trial test runs; it is now.

### #19 More surrogates (not kept)

`empirical_profile` 2 to 5 (28% of tables): LightGBM mean 0.7869 to 0.7857,
forest 0.6989 to 0.7004, forest 95th percentile up. More of the same no
longer helps; what still gives the surrogates away matters more. Against
the real tables alone, the surrogates of #19 reach an AUC of 0.82 (the
parametric fits of #18: 0.92). What remains are the known limits of
Gaussian surrogates: real records are time-asymmetric (share of rising
steps, 10th to 90th percentile, 0.40 to 0.57 against 0.47 to 0.52),
intermittent (still, then a jump: short turning rate 0.20 against 0.40,
kurtosis of the coarse steps, 90th percentile, 41 against 16) and trending
(coarse linear trend, 90th percentile, 0.67 against 0.27); random phases
make a series symmetric, evenly busy and scatter a trend.

### #20 and #20b The record's own steps (kept as #20b)

The bank also keeps 101 quantiles of each record's steps from row to row and
its straight-line slope. A surrogate (70%) has its steps rank-mapped onto the
record's steps, cumulated, and mapped onto the record's value distribution
again; the rank map keeps ties, so a flat run stays flat. The record's trend
is added before (its sign kept 70% of the time, size jittered by about 30%).
1 ms per series.

#20: the surrogates looked more real (0.225 against 0.198), both means fell
a little, but both 95th percentiles rose (0.9860 to 0.9881, 0.9794 to
0.9818): electricity and solar became easier to recognise, as rebuilding a
series from its steps smears a phase-locked cycle. #20b maps steps only for
records without a cycle: means 0.7869 to 0.7836 and 0.6989 to 0.6963, 95th
percentiles 0.9860 to 0.9863 and 0.9794 to 0.9800 (within the band on
average); split by recording 0.7620 to 0.7599 and 0.6705 to 0.6696, 95th
percentiles 0.9842 to 0.9846 and 0.9704 to 0.9703. Kept.

### #21 The guide retrained (kept)

The parameter vector gains the knobs of `empirical_profile` and seven
numbers of the bank record it draws from (cycle length, share at the floor,
resolution, slope, size of the remainder, cycle-to-cycle spread, source).
New fields are appended: a guide reads the first numbers it was trained on.
`guide.json` lists the families a guide judges; the first guide, without
the list, keeps leaving `empirical_profile` alone, so #20b's models could be
rebuilt from their seeds exactly.

Trained on #20b (45,753 tables, drawn under the first guide): out-of-fold
Spearman 0.39 (R2 0.16; the first: 0.49), the quarter it rates best 0.263
against 0.173 overall. It replaces the first guide; `GUIDE_CENTRE` -1.43 (its
90th percentile). LightGBM mean 0.7836 to 0.7812, forest 0.6963 to 0.6970;
95th percentiles 0.9863 to 0.9851 and 0.9800 to 0.9786; split by recording
0.7599 to 0.7571 and 0.6696 to 0.6694, 95th percentiles 0.9846 to 0.9831 and
0.9703 to 0.9688. 50,000 tables in 500 s (561 s before: it redraws less).
Kept.

### #22 Values phase by phase (kept)

The p95 is held up by the records with a strong cycle (solar 0.957,
hydraulic 0.90, metropt3 0.89, electricity 0.85). One value distribution
for a whole solar record cannot put its zeros at night only. The bank keeps,
for each record with a cycle, 21 quantiles of its values in each of 24
phases of the cycle (2,243 records). 80% of such surrogates are rank-mapped
within their phase onto that phase's distribution, blended smoothly between
neighbouring phases (no staircase); a low day keeps a low rank through the
day. Means 0.7812 to 0.7809 and 0.6970 to 0.6960, 95th percentiles 0.9851
to 0.9850 and 0.9786 to 0.9780; split by recording 0.7571 to 0.7526 and
0.6694 to 0.6665 (95th percentiles 0.9831 to 0.9829, 0.9688 to 0.9693).
Kept, though small.

### Why the surrogates still lose (after #22)

Surrogates score a mean P(real) of 0.265 (all generated tables: 0.171), the
real tables they imitate about 0.78; solar surrogates 0.23 against 0.96 for
real solar. Drawn alone and set against their own source, solar surrogates
are told apart perfectly (AUC 1.0), electricity at 0.91. Real solar is
extremely regular: exactly two mean crossings a day (crossing rate 0.014 in
every table), correlation at half a day -0.30, smooth from row to row
(correlation of the steps 0.59; surrogates about 0).

A finding about the measure: the coarse view averages blocks of
`rows // 512` rows (at most four), so a table's length sets the time scale
of its coarse descriptors. Real tables: 35% hold 1,536 to 2,047 rows (blocks
of three; every solar table holds 1,993), 1% hold 1,024 to 1,535; generated:
15% and 15%.

### #23 and #23a Table lengths and per-cycle fits (not kept)

#23 changed two things. `long_rows_probability` (new setting, default 0):
among tables not at full length, this share holds 1,536 to 2,055 rows (0.6;
expected block shares close to the real ones). And the bank fitted each
cycle its own level and size against the mean profile, with the memory from
cycle to cycle, so a cloudy day is a lower arc rather than noise (solar's
remainder: median size 0.50 to 0.22). Solar improved (0.959 to 0.946, forest
0.933 to 0.907) but tablet compression and Tennessee Eastman worsened: means
0.7809 to 0.7838 and 0.6960 to 0.6986. #23a, per-cycle fits alone: 0.7812,
0.9859, 0.6961, 0.9782, slightly worse than #22. The per-cycle fits are
reverted; the length setting stays in the code at 0 and is tested alone
next. (The test run before #23 had failed: the new setting's range check
rejected generators with short tables; it now applies only when the setting
is used, and trials start only when the tests pass.)

### #23b to #23d Table lengths (not kept)

Each real source has its own length: every tablet compression table holds
512 to 1,023 rows, Tennessee Eastman below 1,024, solar, kelmarsh, neats,
boiler and caster 1,536 to 2,047, electricity and 3W 2,048 and more.

#23b (lengths alone, 60% of the shorter tables at 1,536 to 2,055 rows):
solar 0.957 to 0.945, but tablet compression 0.716 to 0.778 and Tennessee
Eastman 0.796 to 0.832; means up. #23c, a new setting `row_ranges` ((low,
high, weight) ranges for the tables not at full length) set to the real
shares: means 0.7861 and 0.6985. This was a reasoning error: the measure
does not reward the real proportions, it needs enough generated tables near
every real cluster (P(real) about r/(r+g)), and the uniform draw had given
512 to 1,023 rows *more* weight (13%) than the real 8.9%. #23d moved only
the overfilled range (1,024 to 1,535: 13% generated, 0.9% real) up: means
0.7848 and 0.6984, Tennessee Eastman and electricity worse too although
their lengths were untouched. A likely reason: the parameter guide was
trained on the old lengths and reads the length. `row_ranges` stays in the
code (the annealing generator's main-generator share draws its own lengths
from 640 rows and passes None); the runner keeps uniform lengths.

### #24 The guide's third round (kept by the user's decision)

Retrained on #22 (44,474 tables): out-of-fold Spearman 0.45 (round two
0.39), the quarter it rates best 0.279 against 0.177 overall; centre -1.29
(its 90th percentile). Means fell clearly, 0.7809 to 0.7768 and 0.6960 to
0.6903, the largest step since #18b; split by recording 0.7526 to 0.7509 and
0.6665 to 0.6618 with the 95th percentiles flat (0.9829 to 0.9831, 0.9693
to 0.9693). But the 95th percentiles rose 0.9850 to 0.9858 and 0.9780 to
0.9785: +0.00065 on average, just outside the band of 0.0005, so by the rule
it was first reverted. The user kept it: the means fall far more than the
95th percentiles rise (the forest's by more than half a point), and the
share of obviously generated tables fell from 2.4% to 1.1%. Now the
committed state (`GUIDE_CENTRE` -1.29); a copy of the guide stays in
`results/model/blind_spots/guides/round3_m22/`.

## Where it stands (2026-12-01, 21:50, stopped by request)

| | P(real \| real) LightGBM mean | p95 | Forest mean | p95 |
|---|---|---|---|---|
| Phase 2 baseline | 0.8430 | 0.9959 | 0.7571 | 0.9968 |
| #17 guide | 0.7993 | 0.9901 | 0.7078 | 0.9844 |
| #18b surrogates | 0.7869 | 0.9860 | 0.6989 | 0.9794 |
| #22 | 0.7809 | 0.9850 | 0.6960 | 0.9780 |
| #24 (committed state) | 0.7768 | 0.9858 | 0.6903 | 0.9785 |

The two big steps came from the parameter guide (#17) and the spectral
surrogates of real records (#18b). The 95th percentile is still about 0.985:
the tables that give it are solar, hydraulic, metropt3 and electricity,
recognised by regular daily or machine cycles. Against their own sources,
pure surrogates are still told apart (solar AUC 1.0, electricity 0.91).

Prepared but not run: *holds* for surrogates. Real 3W and hydraulic tables
repeat the previous reading in 8.5% and 6.2% of rows, their surrogates in
2.1% and 0.9% (these records are on no value grid: the logger writes its
last reading again). The bank would keep each record's share and mean length
of repeats; a surrogate gets repeat runs for the share it lacks, after the
demand term (causal).

Other next steps worth a trial: the round-three guide with a looser centre; per-source surrogate fidelity for solar
(two mean crossings a day, smooth rows); the guide retrained after every
structural change (it reads the parameters it was trained on).


---
---

# Round 2 (from 2026-12-01, 23:00): real_v4 and a new acceptance rule

Everything above is round 1 (real_v3). Round 2 starts from the state of
round 1's trial #24 and measures against a new real collection; trials are
numbered R2-#1, R2-#2, ... Round 1's numbers are not comparable with round
2's.

## What changed in the measure

- **Real collection `real_v4`**: real_v3 plus four sources (1,640 tables):
  battery cycling (744), CWRU bearing (600), CNC milling (160), triaxial
  bearing (136). With SKAB: 26,616 tables, 25,788 usable.
- **Stable splits.** The halves are now cut at a fixed hash threshold rather
  than at the middle of the sorted hashes, so a table keeps its half when
  tables are added: 13,080 training / 12,708 held out (by table) and 12,922 /
  12,866 (by recording). Only 167 of real_v3's 24,155 tables changed half.
  Round 1's real descriptors and splits are kept in
  `results/model/blind_spots/real_v3_round1/`.
- **Empirical bank** moved to `data/01_real_tables/real_v4/empirical_bank.npz`
  and rebuilt from the new training halves (of both splits). For the
  baseline it describes the same 16 sources as before (6,084 entries); CWRU
  is left out like ETT (CC BY-SA: no tables cut from it may be published),
  `--leave-out` names them.
- **Acceptance rule**: a change is kept when the average of the four columns
  (LightGBM mean, LightGBM p95, forest mean, forest p95) falls. The p95 alone
  moves too much from run to run.

## Baseline

| Run | LGBM mean | LGBM p95 | RF mean | RF p95 | Average | Obviously generated (LGBM / RF) |
|---|---|---|---|---|---|---|
| Baseline, sample seed 11 | 0.7809 | 0.9866 | 0.6968 | 0.9791 | **0.8609** | 0.8% / 0.1% |
| Same generator, sample seed 12 | 0.7838 | 0.9870 | 0.7004 | 0.9800 | 0.8628 | 1.1% / 0.0% |

Split by recording (seed 11): LightGBM 0.7557 / 0.9851, forest 0.6712 /
0.9728 (average 0.8462).

Run-to-run noise: the same generator with another sample seed moved the
average by 0.0020 (mostly the means). Trials use seed 11 like the baseline;
a gain below about 0.002 is reported as within the noise, though the rule
is applied as it stands.

Held-out real tables by source (LightGBM / forest, seed 11), new sources in
bold: skab 0.31 / 0.28, **milling 0.33 / 0.33**, pronto 0.43 / 0.34, batadal
0.46 / 0.48, caster 0.52 / 0.36, boiler 0.52 / 0.39, ett 0.52 / 0.35,
battery 0.55 / 0.52, neats 0.64 / 0.51, kelmarsh 0.66 / 0.53, tablet
compression 0.71 / 0.62, mds 0.76 / 0.68, 3w 0.76 / 0.66, tennessee eastman
0.79 / 0.74, electricity 0.84 / 0.76, **triaxial bearing 0.86 / 0.80**,
hydraulic 0.90 / 0.84, metropt3 0.90 / 0.83, **battery cycling 0.95 /
0.92**, solar 0.96 / 0.94, **CWRU bearing 0.97 / 0.93**.

## Trials (round 2)

| # | Change | LGBM mean | LGBM p95 | RF mean | RF p95 | Average | Kept |
|---|---|---|---|---|---|---|---|
| R2-0 | Baseline (round 1 #24 against real_v4) | 0.7809 | 0.9866 | 0.6968 | 0.9791 | 0.8609 | - |
| R2-1 | Bank also describes battery cycling, milling, triaxial bearing | 0.7797 | 0.9851 | 0.6981 | 0.9791 | 0.8605 | yes (within noise) |
| R2-2 | Holds: surrogates repeat the previous reading as often as their record did | 0.7794 | 0.9854 | 0.6971 | 0.9800 | 0.8605 | no (tie: 0.86048 vs 0.86050) |
| R2-3 | R2-2 plus a cycle counter (charge/discharge integrators) and a seasonal meter (solar, electricity) | 0.7765 | 0.9857 | 0.6951 | 0.9769 | **0.8586** | yes |
| R2-4 | Vibration family (bearing rigs), weight 0.5 | 0.7764 | 0.9861 | 0.6960 | 0.9771 | 0.8589 | no |
| R2-5 | Seasonal meter: half its readings joined by straight lines between every 3rd/6th/12th value | 0.7800 | 0.9856 | 0.6987 | 0.9775 | 0.8605 | no |
| R2-6 | Bank: stored resolution found despite floating-point gaps | 0.7756 | 0.9853 | 0.6944 | 0.9762 | **0.8579** | yes |
| R2-7 | Battery cycler (CC-CV current or voltage), weight 0.3 | 0.7769 | 0.9855 | 0.6945 | 0.9756 | 0.8581 | no |
| R2-7b | R2-7 with irregular logging joined by straight lines, exact rests, no grid | 0.7771 | 0.9848 | 0.6947 | 0.9765 | 0.8583 | no |
| R2-8 | Pressure switch (compressed-air receiver), weight 0.5 | 0.7769 | 0.9841 | 0.6974 | 0.9760 | 0.8586 | no |
| R2-9 | Parameter guide round 4, trained on R2-6, centre −1.22 | 0.7750 | 0.9845 | 0.6943 | 0.9764 | **0.8576** | yes |
| R2-10 | R2-9 plus vibration (0.5), battery cycler (0.3, as R2-7b), pressure switch (0.5) | 0.7777 | 0.9833 | 0.6971 | 0.9746 | 0.8582 | no (p95 better, means worse) |
| R2-11 | Solar power: clear and cloudy spells over several days | 0.7756 | 0.9844 | 0.6950 | 0.9757 | 0.8577 | no (tie) |
| R2-12 | Vibration (0.25), battery cycler (0.15), pressure switch (0.25): R2-10 at half weight | 0.7748 | 0.9835 | 0.6940 | 0.9748 | **0.8568** | yes |

### R2-1 attribution and counter pilot (2026-12-02)

On the fixed holdouts, permuting short-window grid fit cost 0.0088 AUC,
second-difference autocorrelation 0.0074, and coarse grid fit 0.0064
(1,500 rows, three permutations per descriptor). Forest SHAP on its 120
highest-scoring real rows identified low coarse and short sample entropy
(+0.036 and +0.035 mean contributions to P(real)). Coarse seasonal strength
had a median of 0.955 there and contributed +0.025. Among its 120 most
confident synthetic predictions, 71 had no plant. High coarse trend strength
contributed -0.017 on average across the 120.

Of the 635 highest-scoring real rows, hydraulic supplied 148, solar 125,
battery cycling 100, and MDS 98. Charge-in and charge-out counters accounted
for 64 of the battery cases. On the real training half these counters rise
on 98–100% of moving steps and reset abruptly. The existing totalizer's
median was 51%. A pilot integrating a current until cutoff reached 98–100%
and matched the median crossing rate (0.0039) for both channels.

Testing the new counter through the SCM exposed a second gap. A forest
separated 193 real training counters from 315 generated ones with AUC 0.998.
Real discharge counters typically spent 83% of a cycle near zero. Adjusting
idle time and varying cycle length and capacity reduced pilot AUC to 0.989
and real mean/p95 from 0.855/0.994 to 0.746/0.922. Coarse sample entropy
then matched at 0.021. Coarse slow-band power remained too low (0.160
versus 0.426). These are family-specific pilot scores.

### R2-2 and R2-3 (2026-12-02)

**R2-2, holds.** Real 3W and hydraulic records repeat their previous reading
on 6-8% of rows, surrogates of them on 1-2%. The bank now stores each
record's share of repeats (`hold_share`) and their mean run (`hold_run`);
a surrogate (90% of them) adds the repeats it still lacks, as runs that copy
an earlier row, so it stays causal. The average did not move (0.86048 against
0.86050): not kept on its own, but kept as the ground of R2-3, which was
measured with it.

**R2-3, cycle counter and seasonal meter** (built by the Codex session that
also wrote the R2-1 attribution above; it ran out of quota before measuring
this, so it was measured again from scratch).

- `cycle_counter` (weight 0.35): a charge or discharge counter that
  integrates a current until cut-off and resets at each cycle boundary, with
  idle time, run-to-run cycle length and capacity varied (see the counter
  pilot above).
- `seasonal_meter` (weight 1.2, `src/01_data_generation/seasonal_meter.py`):
  a day profile with day-to-day deviations correlated across the phases of
  the day (four factors of the daily residuals), a within-day remainder with
  its measured spectrum and spread per phase, bounds and stored resolution.
  Its bank (`data/01_real_tables/real_v4/seasonal_meter.npz`, not in git) is
  built by `src/13_dataset_similarity/seasonal_meter_bank.py` from the solar
  and electricity tables in the training half of both splits.

Average 0.8586 against 0.8605 (−0.0020, at the edge of the run-to-run noise,
but every column but LightGBM's p95 fell). Battery cycling fell from 0.94 /
0.92 to 0.89 / 0.85, electricity from 0.84 / 0.76 to 0.79 / 0.69, solar from
0.96 / 0.94 to 0.95 / 0.92. Split by recording: 0.7471 / 0.9838, 0.6650 /
0.9691 (average 0.8413, was 0.8462). Kept.

### R2-4, vibration (not kept)

The two bearing rigs (CWRU, triaxial bearing) were separable from every
generated table at AUC 1.0. On the coarse view (block means) a vibration
record is near-white noise with no slow power and a high crossing rate, and
on the short view a smooth narrow-band ring: nothing in the generator was
like it. The new `vibration` family is stationary around zero: one to
three second-order resonances (centre 0.02-0.35 cycles per sample) rung by
broadband noise and, in some draws, by the impacts of a bearing defect at
its passing period; shaft tones with harmonics and a slowly wandering
speed; white noise; a 16-bit-like stored resolution. Three kinds: a ringing
structure, a hum (shaft tone over broadband noise), or anything between.

CWRU fell from 0.97 / 0.94 to 0.95 / 0.89, triaxial bearing from 0.86 / 0.81
to 0.79 / 0.75, but the average went up by 0.0003 (noise level: the other
sources moved a little the other way). Not kept; the code is kept aside for
a retry with a larger weight.

### R2-5, straight lines in the seasonal meter (not kept)

Real solar tables are 10-minute values that lie on straight lines between
hourly ones (straight share 0.055 against 0.015 in the seasonal meter's
solar tables). Half of the seasonal meter's draws now join every 3rd, 6th or
12th value by straight lines (demand applied afterwards, row by row). Solar
moved only from 0.945 / 0.918 to 0.942 / 0.923 while electricity rose from
0.79 / 0.69 to 0.81 / 0.72: the electricity draws should not have been
interpolated. Average 0.8605 against 0.8586. Not kept.

### R2-6, the bank finds the stored resolution again (kept)

Surrogates of hydraulic records had 99% distinct values against 58% in the
real tables. The bank's grid detection took the smallest gap between
distinct values as the grid step, and two copies of one reading that differ
by 1e-15 (floating point) made that gap meaningless: 81% of hydraulic
records, 57% of 3W and 10% of MDS were stored with no grid. Gaps below a
billionth of the span are now ignored, and the grid is read from the
recorded values only (not from values filled in over gaps). Hydraulic
records without a grid: 81% to 20%; 3W stays at 57% (genuinely continuous).
The guide was not retrained.

Average 0.8579 against 0.8586; hydraulic 0.897 / 0.846 to 0.891 / 0.842.
Split by recording: 0.7490 / 0.9846, 0.6640 / 0.9686 (average 0.8416).
Kept. (The first run of this trial was stopped for low system memory; it
was rerun with six workers.)

### R2-7 and R2-7b, a battery cycler (not kept)

Real battery-cycling current and voltage follow a CC-CV protocol: discharge
at constant current (sometimes in two steps) to the lower voltage, rest,
charge at constant current to the upper voltage, hold it while the current
tapers, rest. `battery_cycler` simulates it (state of charge, open-circuit
curve with a knee when empty, internal resistance and a slower
polarisation) and records the current or the voltage; Codex's
`cycle_counter` already covered the two charge counters. R2-7 moved the
average by +0.0002 and the channels barely: the real tables are linear
interpolations of irregular log times (straight share 0.69 against 0.07),
not on a grid, and rest exactly at zero current or at the upper voltage.
R2-7b logs 70% of draws at irregular moments joined by straight lines (with
the demand then ignored, so that it stays causal) and holds exact values at
rest. Battery current fell from 0.93 / 0.88 to 0.90 / 0.85 and voltage from
0.91 / 0.91 to 0.90 / 0.87, but the source is 3% of the real tables and the
average rose by 0.0004, inside the run-to-run noise. Not kept; it may come
back together with the other targeted families.

### R2-8, a pressure switch (not kept)

MetroPT-3 is a train's air compressor: the receiver's pressure drains in a
straight line until the lower limit, the compressor fills it steeply up to
the upper limit and unloads; the loading line (TP2) shows a pulse while it
loads, H1 the pressure while unloaded, the motor current loading, idling
and off, the drain valve rare spikes. `pressure_switch` simulates that
cycle (fill time a share of the drain time, a fill that slows near the top,
half the draws with an exactly straight drain and no noise, randomness
drawn up front so the readings stay causal) and records one of the five
channels. MetroPT-3 fell from 0.900 to 0.889 (LightGBM; TP3 0.921 to 0.902,
reservoirs 0.911 to 0.893), but the forest mean rose and the average went
from 0.8579 to 0.8586. Not kept.

A pattern across R2-4, R2-7b and R2-8: a family aimed at one source lowers
that source a little, but its weight takes generated tables away from all
other sources, and with a single source at 3-7% of the real tables the net
effect is inside the run-to-run noise (about 0.002).

### R2-9, the parameter guide's fourth round (kept)

The guide was still round 1's third (trained on #22), and judged neither
the seasonal meter nor the cycle counter. Retrained on R2-6's 50,000 tables
(45,368 usable): out-of-fold Spearman 0.468 (round 3: 0.454), R2 0.244; the
predicted best quarter has a mean P(real) of 0.285 against 0.185 overall.
Centre at the 90th percentile of its predictions (−1.22), as in round 3. The
guide's family list gained the round-2 families (appended, so earlier codes
keep their meaning), and `guide.json` now lists only the families present in
its training tables (27), so a family added later is not judged by a
guide that never saw it. Saved in `results/model/blind_spots/guides/round4_r2_06/`.

Average 0.8576 against 0.8579 (inside the noise), with fewer obviously
generated tables (LightGBM 1.8% to 1.1%, forest 0.4% to 0.0%); sampling
took as long as before (735 s against 748 s for 50,000 tables). Split by
recording: 0.7477 / 0.9822, 0.6669 / 0.9671 (average 0.8410). Kept.

### R2-10, the three targeted families together (not kept)

Vibration, battery cycler and pressure switch at once, on the round-4 guide
(which does not judge them). Both p95 values fell (LightGBM 0.9845 to
0.9833, forest 0.9764 to 0.9746), as did every targeted source (CWRU 0.95 /
0.88, triaxial bearing 0.78 / 0.74, MetroPT-3 0.88 / 0.81, battery cycling
0.88 / 0.85), but both means rose by about 0.003 and the average went from
0.8576 to 0.8582. Not kept under the rule. The means rise because the new
weight (1.3 of about 16) takes tables from every other family; a version
that makes room elsewhere is worth a trial.

### R2-11, weather spells for solar power (not kept)

Real solar tables (all 1,993 rows: their coarse view averages blocks of 3)
form one tight cluster: one region, one year, 137 plants. Their day-to-day
output varies a lot and persists (clear and cloudy spells: lag-1
correlation of daily means 0.23, coefficient of variation 0.39), where
`solar_power` drew each day's clearness independently and mostly clear.
70% of solar draws now have a persistent day state (AR(1) over days, 0.4-0.9)
mapped onto a wider law of clearness (0.34 and 0.38 on the same measures).
Solar did not move (0.95 / 0.93) and the average tied (0.8577 against
0.8576): only about 70 solar-power tables reach the test set (the guide,
trained before the change, keeps few of them), too few to add density near
the real cluster. Not kept. The seasonal meter's solar entries are poor too
(mean P(real) 0.10 against 0.31 for its electricity entries).

### R2-12, the three targeted families at half weight (kept)

In R2-10 the round-4 guide thinned the families it judges while the three
new ones passed unjudged, so they were over-represented (1,346 vibration
tables among 40,000 at a mean P(real) of 0.08). At half the weight all four
columns fell: average 0.8568 against 0.8576. Split by recording: 0.7486 /
0.9798, 0.6661 / 0.9638 (average 0.8396, was 0.8410). Kept.

## Why the top stays near 1.0 (diagnosis, 2026-12-02)

Measured on R2-9, the committed state before R2-12. Scripts: scratchpad
`top5.py`, `top5b.py` (not in the repository).

**1. The certainty is about a table's source, not about real data in
general.** Every held-out table was scored again by a LightGBM whose real
training half held no table of that table's source:

| Held-out real tables | Mean | p95 | Share at 0.98 or more |
|---|---|---|---|
| Source among the real training tables (the measure) | 0.775 | 0.9845 | 9.0% |
| Source withheld from the real training tables | 0.098 | 0.434 | 0.0% |

Solar falls from 0.948 to 0.005, CWRU from 0.968 to 0.064, MetroPT-3 from
0.899 to 0.076, electricity from 0.805 to 0.038. If real data carried a
general mark the generator lacks (a kind of noise, a recording habit), an
unseen source would still score high. It does not: 96% of held-out real
tables lie nearer to a generated table than to any real table of another
source. (Caveat: where neither class has tables, the broad generated class
tends to win, so the withheld score flatters the generator somewhat.)

**2. The top 5% is five tight groups of near-identical tables.**
Electricity (23% of the top 5%), CWRU (16%), hydraulic (13%), MetroPT-3
(13%) and solar (12%) supply 77% of it. A table in the top 5% has its
nearest real training table at distance 0.76 (119 rank-scaled descriptors),
always of its own source, and its nearest generated table at 1.46; solar
and battery-cycling tables sit 0.5 from a sibling, while generated tables
sit 1.8 from their own 5th neighbour. These sources are hundreds of cuts
of one plant, one rig or one year.

**3. The score is a count of neighbours.** With balanced classes, P(real)
near a table is about the real share there over the real share plus the
generated share. For 0.75 the generated share must be a third of the real
share: about as many generated training tables inside a source's group (of
40,000) as the source has real training tables.

| Source | Real training tables (about the number needed) | Generated tables inside | Implied P | Measured mean P |
|---|---|---|---|---|
| CWRU bearing | 302 | 0 | 1.00 | 0.97 |
| Solar | 506 | 6 | 1.00 | 0.95 |
| MetroPT-3 | 845 | 209 | 0.93 | 0.90 |
| Hydraulic | 912 | 184 | 0.94 | 0.89 |
| Battery cycling | 399 | 129 | 0.90 | 0.89 |
| Electricity | 2,013 | 1,635 | 0.79 | 0.81 |
| 3W | 2,006 | 3,666 | 0.63 | 0.77 |
| MDS | 2,871 | 4,706 | 0.65 | 0.76 |

("Inside": nearest real training table is of that source, and no farther
than 90% of the source's own tables are from their nearest sibling.)

**4. The targeted families reach the neighbourhood, not the group.** In
R2-10, of 1,346 vibration tables 712 had CWRU as their nearest real source
and 28 were inside; pressure switch 81 of 1,346 inside MetroPT-3; battery
cycler 0 of 804 inside battery cycling (the cycle counter 108 of 238);
solar power 2 of 351 and the seasonal meter 0 inside solar. Electricity is
the one source that works (seasonal meter 661, metered load 617,
surrogates 295 inside).

**5. The p95 target asks for more than the top 5%.** 67% of held-out real
tables score above 0.75 and 43% above 0.90 (MDS alone 1,130 tables above
0.90). Capping the five tight sources at 0.75 would move the LightGBM p95
from 0.9845 to 0.977 only. A p95 of 0.75 means a third of the generated
density everywhere the real collection is dense: about a third of the
generator's output statistically interchangeable with these 21 sources, in
their proportions.

# Round 3 (from 2026-12-02, 12:30): steering by coverage

Round 2 ends with R2-12 (kept). Its diagnosis showed that P(real) rewards
copies of the 21 sources in their proportions, which is not what the
generator is for. Round 3, the last, asks instead whether the generator can
reach each real table at all. One thing is ruled out by the user: a
generated table must be made from scratch, never from a real table with
jitter or light changes.

## The measure

`blind_spot_measure.py coverage` (run by `run_measure.sh` after the fit):

- Every descriptor is mapped to its rank among the usable real tables, so
  the scale is the same for every trial; missing values sit at -0.25.
- The yardstick is the distance at which real tables have real company: the
  median distance from a held-out real table to its nearest real training
  table, 1.162. (Real tables would cover half of the held-out tables.)
- A held-out real table is **covered** when one of the 40,000 generated
  training tables lies within the yardstick. Adding generated tables
  somewhere can never uncover a table, and a source needs no more generated
  tables for having more sibling tables.
- Reported over all tables, as the mean over sources (each source counts
  once), and per source; with the median distance to the nearest generated
  table and the withheld-source P(real) of the diagnosis.

A first definition (a generated table within its own 5th-neighbour distance;
61% covered) was dropped before any trial: it fell when generated tables
were added near a source (CWRU 0.76 to 0.47 with the vibration family),
because denser generated tables have smaller reaches, and it moved by up to
0.15 per source between sample seeds.

**Acceptance rule:** the coverage score is the mean of the two coverages
(over tables, over sources). A change is kept when the score rises and no
source with 100 or more held-out tables loses more than 0.05. The four
P(real) columns are still reported.

**Rule as amended by the user after R3-1 (2026-12-02, 12:55):** round 3
refines what rounds 1 and 2 reached; it must not undo it. A change is kept
only if, besides the above, the average of the four P(real) columns stays
within 0.005 of where round 2 ended (0.8568, so at most 0.8618). The limit
holds for round 3 as a whole, not per trial.

Run-to-run noise (round 2's baseline generator, sample seeds 11 and 12):
0.1470 / 0.1688 against 0.1457 / 0.1666, a score difference of 0.0018.

## Baseline (R2-12)

| Run | Covered, tables | Covered, mean over sources | Score | Median distance | Withheld-source P(real) mean / p95 |
|---|---|---|---|---|---|
| Round 2 baseline (R2-0), for reference | 0.1470 | 0.1688 | 0.1579 | 1.531 | 0.100 / 0.437 |
| **R3-0: R2-12** | 0.1789 | 0.2127 | **0.1958** | 1.493 | 0.097 / 0.436 |

Covered by source (R3-0): ETT 0.00, milling 0.02, BATADAL 0.04, Kelmarsh
0.05, hydraulic 0.07, MetroPT-3 0.08, 3W 0.09, Pronto 0.09, MDS 0.10,
caster 0.11, battery 0.12, NEATS 0.12, boiler 0.15, CWRU 0.15, electricity
0.18, Tennessee Eastman 0.33, SKAB 0.40, battery cycling 0.44, triaxial
bearing 0.48, tablet compression 0.57, solar 0.88. Round 2 raised battery
cycling from 0.00 (cycle counter), CWRU from 0.00 (vibration), electricity
from 0.11 and solar from 0.79 (seasonal meter).

The distance to the nearest generated table is spread over all 119
descriptors (none carries more than 7% of it for any source); the largest
shares belong to descriptors with few distinct values, where a miss is a
whole step: on a stored grid or not, resting at the ceiling or floor, the
flat run at the end.

## Trials (round 3)

| # | Change | Covered, tables | Covered, sources | Score | LGBM mean / p95 | RF mean / p95 | Kept |
|---|---|---|---|---|---|---|---|
| R3-0 | Baseline (R2-12) | 0.1789 | 0.2127 | 0.1958 | 0.7748 / 0.9835 | 0.6940 / 0.9748 | - |
| R3-1 | Parameter guide trained on closeness to real tables (strength 4, centre −1.53) | 0.1945 | 0.2235 | **0.2090** | 0.8024 / 0.9873 | 0.7218 / 0.9811 | no (amended rule: P(real) average 0.8732) |
| R3-2 | Guide trained on closeness and P(real) together (strength 4, centre −0.99) | 0.1976 | 0.2221 | 0.2099 | 0.7789 / 0.9848 | 0.6972 / 0.9775 | no (CWRU 0.15 to 0.08) |
| R3-2b | R3-2 with the vibration weight doubled (0.5) | 0.1951 | 0.2165 | **0.2058** | 0.7784 / 0.9854 | 0.6970 / 0.9773 | yes (P(real) average 0.8595) |
| R3-3 | Stored resolution for 75% of columns (was 85%) | 0.1965 | 0.2231 | **0.2098** | 0.7804 / 0.9856 | 0.6987 / 0.9770 | yes (P(real) average 0.8604) |
| R3-4 | Stored grids up to 20,000 levels (was 5,000); coarse grids for 22% (was 30%) | 0.1914 | 0.2332 | **0.2123** | 0.7780 / 0.9851 | 0.6944 / 0.9756 | yes, marginal (P(real) average 0.8583) |
| R3-5 | Combined guide retrained on R3-4 (centre −0.97) | 0.1966 | 0.2292 | **0.2129** | 0.7699 / 0.9827 | 0.6878 / 0.9727 | yes (P(real) average 0.8533) |
| R3-6 | Pressure switch reads sensor noise at rest; weight 0.4 | 0.1937 | 0.2201 | 0.2069 | 0.7698 / 0.9826 | 0.6870 / 0.9725 | no |
| R3-7 | Spectral surrogates at weight 3 (was 2) | 0.1911 | 0.2205 | 0.2058 | 0.7704 / 0.9832 | 0.6867 / 0.9723 | no |
| R3-5, sample seed 12 | The committed state drawn again | 0.1870 | 0.2161 | 0.2016 | 0.7731 / 0.9837 | 0.6891 / 0.9736 | (check) |

### R3-1, the guide steers towards real tables (kept at first, withdrawn under the amended rule)

Only 4.9% of generated tables lay within the yardstick of any real training
table (median distance 1.84); most of the generator's output is far from
all real data. The parameter guide now predicts, from a model's parameters,
minus the distance from its table to the nearest real training table
(`guide_train.py near`, then `fit --target near`), instead of the log-odds
of P(real). Closeness is easier to predict (out-of-fold Spearman 0.613, R2
0.395, against 0.468 and 0.244). Strength 4, centre at the 90th percentile
of the predictions, floor 0.1 as before; sampling 780 s for 50,000 tables
(was 735-750 s).

Score 0.2090 against 0.1958, about seven times the run-to-run noise.
Electricity 0.18 to 0.25, Tennessee Eastman 0.33 to 0.41, solar 0.88 to
0.92, battery cycling 0.44 to 0.47; largest loss CWRU 0.15 to 0.13. The
P(real) columns rose (LightGBM mean 0.775 to 0.802, obviously generated 1.1%
to 6.1%): the guide that held them down was replaced. Kept under the first rule and committed (b85ca3c); under the amended rule
its P(real) average of 0.8732 (round 2 ended at 0.8568) is far over the
limit, so it does not stand. R3-2 tries a guide trained on both.

### R3-2, a guide for closeness and P(real) together

Target: closeness plus the log-odds of P(real), each standardised (in units
of distance; `fit --target both`). Out-of-fold Spearman 0.552. Coverage
score 0.2099, as high as R3-1's, with a P(real) average of 0.8596 (0.8568
at the end of round 2; R3-1 0.8732), inside the limit. But CWRU fell from
0.15 to 0.08, over the guard of 0.05: the vibration family scores low on
P(real) and this guide thins it. Not kept as it is; R3-2b doubles the
vibration weight. (The first run of R3-2 was stopped for low system memory
and run again.)

### R3-2b, the combined guide with more vibration (kept)

Vibration weight 0.25 to 0.5, to make up for the guide's thinning. Coverage
score 0.2058 against the baseline's 0.1958 (five times the noise); P(real)
average 0.8595, inside the limit of 0.8618. CWRU 0.15 to 0.12, MetroPT-3
0.08 to 0.05, both inside the guard; gains for electricity (0.18 to 0.25),
tablet compression (0.57 to 0.61), solar (0.88 to 0.93), battery cycling
(0.44 to 0.47). Kept: it replaces R3-1. The guide is saved in
`results/model/blind_spots/guides/r3_02_both/`.

### R3-3, fewer columns on a stored grid (kept)

The descriptor with the largest share of the distance is whether the values
lie on a regular grid. 24% of real tables lie on none (full-precision
values: Kelmarsh, battery, battery cycling, Pronto, BATADAL, half of 3W)
and 11% only partly, against 15% and 5% of generated tables; the generator
stored 85% of its columns on a grid. Now 75%. Score 0.2098 against 0.2058
(twice the noise): CWRU 0.12 to 0.16, triaxial bearing 0.38 to 0.45,
Kelmarsh 0.05 to 0.07; solar 0.93 to 0.89. P(real) average 0.8604. Kept.

### R3-4, finer stored grids (kept, marginal)

With every source counted once, real tables hold far more distinct values
than generated ones (median share of distinct values in the short window
0.54 against 0.18) and fewer flat steps (0.07 against 0.19). Stored grids
now reach 20,000 levels over the span (was 5,000), and 22% of them are
coarse (2 to 40 levels; was 30%). Score 0.2123 against 0.2098, just over
the noise, and split: by source up (0.223 to 0.233: CWRU 0.16 to 0.20,
Tennessee Eastman 0.35 to 0.40, triaxial bearing 0.45 to 0.52), by table
down (0.197 to 0.191: MDS 0.12 to 0.09, tablet compression 0.59 to 0.56,
whose values are coarse). P(real) average 0.8583, better than before. Kept
under the rule.

### R3-5, the combined guide retrained (kept)

The guide of R3-2 was trained before the recording changes of R3-3 and
R3-4 and on tables drawn without it. Retrained on R3-4's 50,000 tables, of
which 9.4% lie within the yardstick of a real training table (4.9% at the
start of round 3; median distance 1.70, was 1.84). Coverage is level (score
0.2129 against 0.2123), but the P(real) columns are the best of all rounds:
average 0.8533 (round 2 ended at 0.8568), obviously generated 0.9% / 0.1%
(was 2.7% / 0.7%), withheld-source p95 0.418. Kept. Guide saved in
`results/model/blind_spots/guides/r3_05_both2/`.

### R3-6, a line at rest reads noise (not kept)

MetroPT-3's loading line, unloaded line and motor current never rest at one
exact value (share of points at the lowest or highest value 0.005); the
pressure switch wrote an exact zero (0.5 to 0.9). With sensor noise at rest,
pure draws of the family (no causal model or recording layer around them)
came within the yardstick of 61% of the real H1 tables (was 7%) and 23% of
TP2 (was 0%). In the full generator MetroPT-3 moved only from 0.073 to
0.081 and the score fell to 0.2069 (from 0.2129; SKAB, BATADAL and caster
lost one to three tables each, which moves the mean over sources). Not
kept. Lesson: what pure draws reach is thinned again by the causal model
around the family, the recording layer and a guide trained before the
change.

### R3-7, more surrogates (not kept)

The spectral surrogates are the nearest generated tables for many sources,
so their weight went from 2 to 3. Score 0.2058 (from 0.2129): battery
cycling 0.49 to 0.56 and hydraulic 0.08 to 0.10, but electricity 0.25 to
0.23 and Tennessee Eastman 0.41 to 0.34. Not kept.

## Where round 3 stands (2026-12-02, 15:40, end of the session)

Committed state: R3-5 (R2-12 plus the combined guide, 75% of columns on a
stored grid, grids up to 20,000 levels).

**The run-to-run noise was underestimated.** The committed state drawn with
a second sample seed scores 0.2016 against 0.2129: a difference of 0.011,
six times what the two seeds of round 2's baseline showed (0.0018). Tennessee
Eastman alone covers 0.41 or 0.26 of its tables. Coverage hangs on single
generated tables that happen to land within the yardstick, and the mean over
sources moves by 0.005 for one table of SKAB (10 held-out tables).

What this means for the trials:

- R3-3, R3-4 and R3-5 (steps of 0.004, 0.003 and 0.001) and the rejections
  of R3-6 and R3-7 (−0.006, −0.007) are all inside the noise. Counting only
  the 14 sources with 100 or more held-out tables, R3-6 and R3-7 tie with
  R3-5 (0.259, 0.262 against 0.260) and the kept chain rises steadily
  (0.238, 0.251, 0.251, 0.255, 0.260), but on seed 12 that number is 0.243.
- Round 3 as a whole: 0.1958 at its start (one seed) against 0.2129 and
  0.2016 (mean 0.207). A gain of about 0.01, of the size of the noise.
- What is solid, because it rests on tens of thousands of tables: the share
  of generated tables within the yardstick of a real training table rose
  from 4.9% to 9.4%, and their median distance to real data fell from 1.84
  to 1.70; the P(real) average did not regress (0.8533 and 0.8549 on the two
  seeds, against 0.8568 at the end of round 2), with obviously generated
  tables at 0.9% / 0.1%.
- The large coverage step happened in round 2, measured after the fact:
  0.158 (R2-0, two seeds agree) to 0.196 (R2-12), from the cycle counter
  (battery cycling 0.00 to 0.44), vibration (CWRU 0.00 to 0.15) and the
  seasonal meter (electricity 0.11 to 0.18).

| State | Covered, tables | Covered, sources | Score | P(real) average |
|---|---|---|---|---|
| Round 2 baseline (R2-0), seeds 11 / 12 | 0.147 / 0.146 | 0.169 / 0.167 | 0.158 / 0.156 | 0.8609 / 0.8628 |
| End of round 2 (R2-12) | 0.179 | 0.213 | 0.196 | 0.8568 |
| End of round 3 (R3-5), seeds 11 / 12 | 0.197 / 0.187 | 0.229 / 0.216 | 0.213 / 0.202 | 0.8533 / 0.8549 |

Real tables themselves would cover 0.50 by construction.

**Open, for a next session:**

- Judge trials on two or three sample seeds, or on the sources with 100 or
  more held-out tables; a single seed cannot resolve steps below 0.01.
- Hydraulic (0.08, real reference 0.81) and MetroPT-3 (0.07, 0.79) are the
  largest gaps. Hydraulic's values are means of faster readings and lie off
  any grid; a recording step "store, then average blocks" is missing from
  the generator. For MetroPT-3 the rest noise of R3-6 (patch kept in the
  scratchpad, `rest_noise.patch`) works on pure draws; it needs a guide
  retrained with it.
- The guide is trained once on tables drawn under the previous guide; a
  further round on R3-5's tables is the cheapest next step.
- The spectral surrogates (round 1) are built from per-record statistics
  (spectrum, cycle profile, value quantiles) and random phases, never from
  a record's series. They are the closest thing in the generator to the
  "real table plus jitter" that round 3 rules out; whether they stay is the
  user's call.

## Round 3, continued (2026-12-02, from 18:15)

Two more hours at the user's request. Every trial is now drawn with two
sample seeds (11 and 12) and judged on the means of the two, against R3-5
drawn with the same two seeds:

| R3-5, two seeds | Covered, tables | Covered, sources | Score | Sources with ≥100 held-out tables | P(real) average |
|---|---|---|---|---|---|
| seeds 11 / 12 | 0.197 / 0.187 | 0.229 / 0.216 | 0.2129 / 0.2015 | 0.260 / 0.243 | 0.8533 / 0.8549 |
| **mean** | 0.192 | 0.223 | **0.2072** | **0.2512** | **0.8541** |

**Rule for these trials (set before any result):** kept when, on the
two-seed means, the score rises, the mean over the 14 sources with 100 or
more held-out tables does not fall, no such source loses more than 0.05,
and the P(real) average stays at or below 0.8618. One seed's score moves by
about 0.008 (0.011 between the two seeds of R3-5), so a two-seed mean moves
by about 0.006 and a difference of two such means by about 0.008: steps
below that are reported as ties in substance even where the rule keeps
them.

Trials can now be drawn side by side: `blind_spots.py sample` reads
generator settings from the environment variable `BLIND_SPOT_SETTINGS` (a
JSON object), so a trial no longer needs the runner edited.

### Trials

| Trial | Change | Covered, tables | Covered, sources | Score (seeds 11 / 12) | Sources ≥100 | P(real) average | Kept |
|---|---|---|---|---|---|---|---|
| R3-5 | Committed state (baseline) | 0.192 | 0.223 | **0.2072** (0.2129 / 0.2015) | 0.2512 | 0.8541 | - |
| R3-9 | Block means for 20% of stored columns | 0.187 | 0.216 | 0.2014 (0.2051 / 0.1977) | 0.2443 | 0.8554 | no |
| R3-8 | Guide's fifth round, strength 4 | - | - | - | - | - | not measured |
| R3-10 | Guide's fifth round, strength 6 | - | - | - | - | - | not measured |

### Hydraulic, looked at again

Real hydraulic tables are of two kinds: the rig's pressure, flow and power
lines step through one fixed load program again and again (levels held for
a phase, a spike at some phase starts), and its slow lines (temperatures,
efficiency, vibration) cycle with it. The values of the 10 Hz lines are
means of ten 100 Hz readings: PS1 is read to 0.01 bar and stored to
0.001 (1,481 distinct values in 2,054 rows, 0.2% repeats); PS5 to 0.0001.

The generator already has a family written for such rigs, `rig_cycle`
(round 1, weight 0, never tried). Pure draws of it came within the
yardstick of no hydraulic table (median distance 2.26; with its own stored
grid removed 2.50, with block means 2.41). It misses on many descriptors at
once (flat runs, the share of the modal value, resting at the ceiling,
seasonal descriptors), so it stays at weight 0; tuning it is more than this
session allowed.

### R3-9, block means (not kept)

A new recording step: among columns stored on a grid, a share has its
stored value made as the mean of 2 to 100 faster readings over the interval
that ends at the row (causal), each with its own noise of 0.3 to 3
instrument steps and rounded to the instrument's step; a decimal step
stores the mean on the next finer decimal step. That is how the hydraulic
rig's 10 Hz values and ten-minute SCADA values (Kelmarsh) are made. On pure
`rig_cycle` draws it moved the grid descriptor to where hydraulic is
(`short_quantum_fit` rank 0.28 against 0.27, was 1.00).

At 20% of the stored columns, on both seeds: score 0.2014 against 0.2072,
lower on each seed; mean over the large sources 0.2443 against 0.2512;
battery (119 tables) loses 0.055; P(real) average 0.8554 against 0.8541.
Hydraulic gains 0.012, battery cycling 0.028 and CWRU 0.020, while Tennessee
Eastman loses 0.041 and MetroPT-3 0.019. The withheld-source p95 is lower
(0.405 against 0.428). Not kept; the step stays in `measurement_layer.py`
with `BLOCK_MEAN_PROBABILITY = 0` (no random number drawn, tables as
before) and a unit test.

### R3-8 and R3-10, not measured

The guide's fifth round was trained on R3-5's seed-11 tables (45,602 usable;
out-of-fold Spearman 0.508, R² 0.271; centre −0.955, its 90th percentile;
saved in `results/model/blind_spots/guides/r3_08_guide3/`). R3-8 (strength
4) and R3-10 (strength 6) were half drawn on both seeds when Claude Code
stopped the session's jobs for low memory (2.5 GB free; a 9.6 GB process
of another session was running). At the user's word the runs were stopped
and not repeated. `guide_train.py fit` now takes several trials at once
(comma-separated, P(real) standardised per trial) and an `--output`
folder; pooling the two seeds of R3-5 (100,000 tables) was prepared but
dropped for time.

### Where round 3 ends (2026-12-02, about 19:30)

The committed generator is unchanged from R3-5. Of this session's ideas
one was measured and failed; the two cheap guide changes are ready to run
(about 30 minutes for both seeds of one trial on a free machine):

    BLIND_SPOT_SETTINGS='{"parameter_guide": ".../guides/r3_08_guide3/guide.txt", "guide_centre": -0.955}'         WORKERS=6 bash results/model/blind_spots/run_measure.sh r3_08_guide3 11
    (and with 12, name r3_08_guide3_seed12; add "guide_strength": 6.0 for R3-10)

Hydraulic and MetroPT-3 stay the largest gaps; for hydraulic the work is a
rig family that holds its program's levels the way the rig does, not its
recording.
