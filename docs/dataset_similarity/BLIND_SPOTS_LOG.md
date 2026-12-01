# Blind spots of the training generator

Real tables that the training generator never makes, found with a classifier,
and the changes to the generator that close them. Started 2026-12-01 on the
branch `feature/generator-blind-spots`.

## Procedure

Tool: `src/13_dataset_similarity/blind_spots.py` (steps `real`, `sample`,
`fit`, `explain`, `sheet`); results in `results/model/blind_spots/`.

- **Real tables:** collection `real_v3` (24,965 tables, 16 sources) and the
  anomaly-free SKAB recording, cut and dealt into 11 tables the same way. Tables
  with fewer than 512 rows (821) are left out on both sides. A hash of the table
  name fixes 10,000 for training; the other 14,155 are held out, the same ones
  in every trial.
- **Generated tables:** 15,000 drawn as a generation run draws them (the
  trend-free quota, the thinned, aggregated and sign-inverted copies, the
  basic-shape tables at their share of a run), seed 1. 10,000 are used for
  training, the rest are held out.
- **Descriptors, outcome only, as float32:** the 56 descriptors of
  `series_features.py` on the latest 512 points and on the whole table in 512
  block means, plus seven descriptors of exact shapes (exact repetition of a
  cycle, exactly straight stretches, flat share, steps, the largest change
  against all, the flat run at the end). Never the number of rows: real sources
  have lengths of their own (Kelmarsh tables are all 2,005 rows long).
- **Classifier:** LightGBM, balanced classes (10,000 against 10,000), three
  seeds averaged.
- **Measure:** the classifier's probability that a held-out real table is real,
  its mean and 95th percentile (lower: the generator makes tables more like
  them). Two baseline samples with different seeds differ by 0.0003 in both, so
  a change is kept when the mean falls by at least 0.002 and the 95th
  percentile does not rise by more than 0.0005.

## Results

| Trial | Mean P(real) | p95 | Median | AUC | Kept |
|---|---|---|---|---|---|
| Baseline, seed 1 | 0.8734 | 0.9972 | 0.9638 | 0.9812 | |
| Baseline, seed 2 | 0.8731 | 0.9975 | 0.9636 | 0.9817 | |
| 1. Coarse resolution and instrument noise | 0.8667 | 0.9972 | 0.9571 | 0.9795 | yes |

### Baseline: what gives real tables away

Shares of tables (at least 512 rows) that show a pattern:

| Pattern | Real | Generated | Sources |
|---|---|---|---|
| A strong regular cycle with rough noise (coarse seasonal strength > 0.8, permutation entropy > 0.9) | 14.1% | 1.4% | electricity, hydraulic, solar, 3W, MetroPT3 |
| Few levels that flicker (at most 8 values in 512 points, alternating moves) | 14.6% | 1.9% | MDS, tablet compression, NEATS, MetroPT3, electricity |
| A sharp-edged program cycle (seasonal strength > 0.7, non-sinusoidal, jumps) | 3.0% | 0.26% | hydraulic, MetroPT3, electricity |
| Every reading held for k rows | 1.5% | 1.3% | Tennessee Eastman (k = 2), boiler |

The surest real tables were electricity consumption (a 96-point day, nearly
rectangular, noisy when busy and quiet at night), the hydraulic test rig (a
600-point program of set levels, a rest at zero and a spike on restart, the
same every cycle), solar power (144-point days, nights at exactly zero), MDS
(readings on a handful of levels) and MetroPT3 (compressor cycles).

### 1. Coarse resolution and instrument noise (kept)

Stored resolution had at least 6 levels across a signal's span, and nothing
was added before rounding, so a reading never flickered between two
neighbouring levels as a quiet signal on a coarse instrument does. Now 30% of
the columns with a stored resolution have 2 to 40 levels
(`COARSE_RESOLUTION_PROBABILITY`), and 40% get instrument noise of 0.15 to 1.2
stored steps before rounding (`RESOLUTION_DITHER_PROBABILITY`). Mean 0.8734 to
0.8667; MDS 0.921 to 0.890, tablet compression 0.890 to 0.848.
