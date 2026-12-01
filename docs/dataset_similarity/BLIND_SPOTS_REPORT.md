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
- **Reported:** mean and 95th percentile of P(real) on the held-out real
  tables for both models; the AUC; the mean P(real) of the synthetic test
  tables and the share below 0.01 (surely synthetic).
- **Decision:** averaged over the two models, a trial is kept when the mean
  falls and the 95th percentile does not rise, or when a clear synthetic
  giveaway disappears without the real side getting worse.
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

| Model | Mean | p95 | AUC | Synthetic mean | Synthetic below 0.01 |
|---|---|---|---|---|---|
| LightGBM | 0.8430 | 0.9959 | 0.9806 | 0.1145 | 19.7% |
| Random forest | 0.7571 | 0.9968 | 0.9746 | 0.1692 | 5.3% |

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

| # | Change | LGBM mean | LGBM p95 | Forest mean | Forest p95 | Synthetic < 0.01 (LGBM / forest) | Kept |
|---|---|---|---|---|---|---|---|
| 0 | Baseline | 0.8430 | 0.9959 | 0.7571 | 0.9968 | 19.7% / 5.3% | |
| 1 | Stored resolution on 85% of columns, 6 to 5,000 levels | 0.8420 | 0.9966 | 0.7494 | 0.9961 | 16.6% / 1.0% | yes |

### #1 Stored resolution like real records (kept)

`RESOLUTION_PROBABILITY` 0.6 to 0.85, and a new setting `resolution_levels`
(`RESOLUTION_LEVELS = (6, 5000)` in the runner; it was 6 to 20,000). Checked
on 3,000 tables before the trial: distinct values in the latest 2,048 points
at the 10th, 25th, 50th, 75th and 90th percentiles 9, 21, 134, 808, 1,786
against 8, 19, 183, 744, 1,705 in the real tables (before: 10, 33, 493,
1,512, 2,041). Result: both means lower (averaged -0.0044), the 95th
percentile unchanged on average (+0.0007 LightGBM, -0.0007 forest), and the
share of surely synthetic tables down from 5.3% to 1.0% for the forest. Kept.
