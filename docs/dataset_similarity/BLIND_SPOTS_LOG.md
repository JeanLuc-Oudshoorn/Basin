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
| 2. Operating programs (first form), on 1 | 0.8676 | 0.9973 | 0.9562 | 0.9802 | no |
| 3. Setpoint lines and steps, no basic tables, on 1 | 0.8667 | 0.9971 | 0.9565 | 0.9797 | yes (not worse) |
| 4. Operating programs, second form, on 3 | 0.8653 | 0.9969 | 0.9551 | 0.9796 | (became 4b) |
| 4b. Same, long quiet exact programs, seed 1 | 0.8664 | 0.9974 | 0.9563 | 0.9798 | |
| 4b. Same, seed 2 | 0.8638 | 0.9973 | 0.9538 | 0.9803 | yes (not worse) |
| *From here: 25,000 tables, two classifiers on disjoint halves, seed 3* | | | | | |
| Reference after 4b | 0.8649 | 0.9971 | 0.9529 | 0.9793 | |
| 5. Interpolated recording, rounded before joining | 0.8644 | 0.9971 | 0.9526 | 0.9792 | (became 5b) |
| 5b. Interpolated recording, joined before rounding | 0.8620 | 0.9969 | 0.9498 | 0.9785 | yes |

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

### 2. Operating programs, first form (discarded)

A new pattern `program_cycle`: a machine's program of phases (set levels
reached by a step, sometimes with a spike, a ramp or a settling curve),
repeated cycle after cycle, often exactly. Weight 0.8 put it in 7% of the
tables. Mean 0.8676 (+0.0009): no gain. Against the hydraulic rig its tables
differed in ways that can be put right: the rest phase was often not the
lowest level (floor rest share 0.016 against 0.12), cycles were short (a
median of 22 points where hydraulic and MetroPT3 run 100 to 600), and 35% had
no noise at all, where the rig's plateaus carry a little. The code stays at
weight 0 for a second form.

### 3. Setpoint lines and steps from the causal model (kept)

The user's wish: the generator should make plain lines and single steps
itself, instead of a fixed number of extra tables per run. A new pattern
`setpoint_schedule`, a value someone sets: a level line (20%), one change
that never goes back (35%), a straight ramp over the whole table or with a
hold before or after it (25%), or two to four changes with long holds (20%).
60% have no noise and are recorded as set (neither damped nor rounded);
constant outcomes are allowed for this pattern only. Weight 0.25 (about 2% of
the tables; the basic tables were 0.35% of a run). The basic-table counts are
now 0 (`basic_shapes.py` stays for annealing recipes). These shapes are rare in
real tables (near-flat 0.9% of real tables against 0.4% generated, single steps
under 0.1% on both sides), so the change was held to "not worse" rather than
"better": mean 0.8667 (unchanged), 95th percentile 0.9971 (-0.0001).

### 4 and 4b. Operating programs, second form (kept as not worse)

`program_cycle` again, with the rest phase as the floor (zero or below every
working level, read without noise in 60% of programs), longer cycles (60% of
programs between 60 points and the longest cycle a table holds 1.5 times), and
spikes only when a working phase starts. Trial 4: mean 0.8653. But only 44 of
1,222 program tables repeated exactly, two of them with a cycle over 500
points, while trial 3 had removed the 20,000 basic tables of exact cycles per
run. Trial 4b: half of the exact programs (40% of programs) are quiet and
recorded as they are, and half get a cycle between half and all of the longest
that fits 1.5 times: 120 exactly repeating tables, 50 of them with cycles of
500 points or more.

**The measure is noisier than the two baselines suggested.** Trial 4b drawn
with seed 1 and seed 2 gives 0.8664 and 0.8638: the same generator, 0.0026
apart. Trials 2 to 4b are all within that. Trial 4b is kept as not worse
(two-seed mean 0.8651 against 0.8667 for trial 3), as the generator's own
replacement for the exact cycles of the basic tables. From here on every
trial is measured on a larger sample with two classifiers on disjoint halves
of it (see below).

### A sturdier measure

From the reference after trial 4b on, a trial draws 25,000 tables (seed 3) and
trains two classifiers, three seeds each, on disjoint halves of 10,000
generated tables, each against the same 10,000 real tables; the measure is the
mean of the two. Both halves are reported, so a trial shows its own spread.

### 5 and 5b. Interpolated recording (kept)

3W (3,950 tables, 16% of the real ones) was recorded at irregular moments,
often when the value moved, and joined by straight lines onto the regular
clock: straight stretches of very different lengths, no noise, values off any
grid. The generator joined readings only at regular spacing (`smooth_drift`,
every 4 to 150 points). New recording mode `interpolated`
(`INTERPOLATED_RECORDING_PROBABILITY = 0.06` per continuous column): the
historian keeps readings at irregular moments (gaps of 5 to 300 points on
average, lognormal) or by exception (a move larger than a share of the span
plus two to six times the point-to-point noise since the last kept reading,
and one at least every 30 to 1,000 points), and the export joins them with
straight lines. In trial 5 the stored resolution was applied before joining:
93% of the moving points were on exact lines against 27% in 3W, whose export
writes the joined values with its own digits. With the joining first (5b):
mean 0.8649 to 0.8620 (halves 0.8614 and 0.8625), 3W 0.838 to 0.818.
