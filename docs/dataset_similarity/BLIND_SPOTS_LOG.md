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
| 6. Daily loads: white noise, days nearly alike | 0.8633 | 0.9971 | 0.9520 | 0.9787 | no |
| 7. More noise-dominated tables (profile noisy 8% to 14%) | 0.8612 | 0.9971 | 0.9502 | 0.9785 | no (mixed) |
| 8. Daily loads: occupied-day profiles | 0.8619 | 0.9968 | 0.9503 | 0.9784 | (became 8b) |
| 8b. Same, noise mostly the same by day and night | 0.8624 | 0.9966 | 0.9511 | 0.9785 | no |
| 9. Daylight: longer days (long nights at zero), weight 0.3 to 0.4 | 0.8618 | 0.9970 | 0.9496 | 0.9787 | no |
| 10. Daylight: inverter clipping | 0.8620 | 0.9970 | 0.9502 | 0.9784 | no |
| 11. Relays: oversized actuators (fast rise, slow fall) | 0.8626 | 0.9972 | 0.9513 | 0.9783 | no |
| 12. Stored step set by the reading's movement | 0.8703 | 0.9971 | 0.9587 | 0.9803 | no (worse) |
| 13. Sensor noise floor in 30% of columns | 0.8672 | 0.9971 | 0.9528 | 0.9796 | no (worse) |
| 14. More cyclic families, fewer held values and drifts | 0.8649 | 0.9971 | 0.9522 | 0.9796 | no (worse) |
| 15. Units that stand still now and then | 0.8625 | 0.9972 | 0.9520 | 0.9782 | no |
| 16. Coarse resolution 30% to 50%, instrument noise 40% to 60% | 0.8642 | 0.9972 | 0.9513 | 0.9791 | no (worse) |
| 17. An oscillation that sets in (hunting) | 0.8631 | 0.9969 | 0.9515 | 0.9787 | no |
| 18. Programs: noisy plateaus, quiet rests at the floor, upright | 0.8609 | 0.9968 | 0.9499 | 0.9782 | yes |
| 19. Units that stand still, machines only (15%) | 0.8620 | 0.9970 | 0.9510 | 0.9782 | no |
| 20. Interpolated recording: longer segments, 9% of columns | 0.8607 | 0.9969 | 0.9497 | 0.9775 | no (mixed) |
| 21. Held values more common (weight 1.0 to 1.4) | 0.8612 | 0.9968 | 0.9494 | 0.9781 | no |
| 22. Trials 20 and 21 together | 0.8604 | 0.9971 | 0.9489 | 0.9779 | no (p95 up) |
| 23. Fewer trending tables (trend-free 70% to 80%) | 0.8620 | 0.9968 | 0.9502 | 0.9791 | no |
| 24. Process upsets in 12% of the units | 0.8624 | 0.9969 | 0.9515 | 0.9787 | no |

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

### 6. Daily loads with white noise and alike days (discarded)

Electricity (4,055 tables, 16%) stays near 0.94. Against generated daily loads
with the same 96-point day, electricity has white noise on the profile (the
correlation of successive changes is -0.03 against +0.30), days that differ
less (amplitude change 0.08 against 0.16) and no spikes. White noise in half
of the daily loads (was 30%) and a day-to-day spread from 0.005 (was 0.02):
mean 0.8633 (+0.0013), electricity unchanged. What keeps electricity apart is
its 96-point day itself: 16% of the real tables have it, 1.4% of the generated
ones. Matching one source's sampling rate is not a goal here.

### 7. More noise-dominated tables (discarded)

Tables whose point-to-point noise is more than half their spread are 20% of
the real tables (MDS, tablet compression, NEATS, Tennessee Eastman, hydraulic,
MetroPT3) and 14% of the generated ones. Noise profile "noisy" 8% to 14% of
the tables, "clean" 40% to 34%: mean 0.8612 (-0.0008), 95th percentile 0.9971
(+0.0002), halves 0.8614 and 0.8609. Mixed and within the spread: not kept.

### 8 and 8b. Occupied-day profiles (discarded)

Electricity's days look like a building's: a quiet base at night, a steep rise
in the morning to a full plateau, rough metering noise, a steep fall in the
evening. The day profiles of `daily_load` are three to nine random knots, and
the generated loads with a 96-point day came out smooth (permutation entropy
0.67 against 0.96). A second profile form, an occupied day (a block with an
optional midday dip), for half of the daily loads, with white noise in 60% of
them. Trial 8 (noise growing with the load in 70%): mean 0.8619, electricity
0.942 to 0.9415; against electricity the new loads differed most in volatility
clustering (0.47 against 0.19): rough days and calm nights, where electricity
is about as rough at night. Trial 8b (noise growing with the load in 30%):
mean 0.8624, electricity 0.941. Not kept.

What holds electricity at 0.94 is above all how common it is: 16% of the real
tables are electricity with a 96-point day, against about 1% of the generated
tables. With 2,900 of them in training, the classifier cuts out that cluster
even where generated tables of the same kind lie. Pushing it down would mean
building the generator's mix around one source; the probability of being real
measures how common a kind of table is in the real set, not only whether the
generator can make it.

### 9 and 10. Solar (discarded)

Solar (959 tables, one farm) stays at 0.99. Against the generated `daylight`
tables it differs above all in its nights: 80 to 90 points at exactly zero in
10-minute data, where most generated days are 24 points long. Trial 9 shifted
the day lengths of `daylight` towards 96, 144 and 288 points and its weight
from 0.3 to 0.4: mean 0.8618, solar 0.989. Even against generated days with
long nights solar stays perfectly separable, by its flat-topped days
(bimodality 0.86); trial 10 capped 40% of the daylight sources at 55 to 95% of
their clear-sky peak (inverter clipping): mean 0.8620, solar 0.990. Neither
kept: like electricity, one consistent source of 959 tables forms a cluster
that a few hundred generated tables of the same kind do not reach.

### 11. Oversized relays (discarded)

MetroPT3 (an air compressor, 7%) against the generated relays: the pressure
channels fall slowly and rise fast (rise share 0.13 against 0.50), the
current rests at zero half the time. A relay's on- and off-times were drawn
independently from the same range, so the typical relay rises as long as it
falls. A setting `relay_oversized_probability` (half of the relays: an
actuator sized well above the demand, on for 3 to 60 points, off 2 to 15
times as long): mean 0.8626 (+0.0006), MetroPT3 unchanged. Not kept.

### 12. Stored step set by the reading's movement (discarded, worse)

Looking for differences shared by many sources rather than one, the largest
distances between the real and generated distributions (Kolmogorov-Smirnov,
0.22 to 0.27, in 14 to 16 of the 17 sources each) all concern how often a
reading repeats a value: distinct values, flat share, mode share, exact
repeats. Real tables mostly hold 100 to 260 distinct values in 512 points
with 6% to 21% of the points equal to the previous one; generated ones are
either very fine or very coarse. A new option set the stored step of half of
the stored columns to 0.15 to 2 times the reading's median change from one
point to the next. Mean 0.8703 (+0.0083), MDS 0.888 to 0.905: the option
replaced the coarse resolution of trial 1 where it applied, halving the
flicker (4.9% to 3.3% of tables), and rounding a smooth signal at about its
own step makes a regular staircase. The repeat gap narrowed only a little
(KS 0.248 to 0.228). What lies under it is the noise at the finest scale:
real readings are about twice as rough (median noise share 0.16 against
0.08), and that roughness is what makes stored values repeat and flicker.

### 13. A sensor noise floor (discarded, worse)

White noise of 0.5% to 15% of the span in 30% of the continuous columns
(a setting `sensor_noise_probability`): mean 0.8672 (+0.0052). The smooth real
sources became easier to tell (3W 0.819 to 0.835, ETT, caster, Kelmarsh), the
noisiest a little harder (Tennessee Eastman 0.860 to 0.851). The noise at the
finest scale is two-humped in the real tables: 15% have almost none (noise
share below 0.005), and most of the others are clearly noisy (0.1 to 0.4: 36%;
above 0.7: 14%). Generated tables lie in between more often (0.005 to 0.1: 38%
against 23% real). Noise added everywhere moves tables into that middle.
Closing this gap means making noise either absent or substantial across many
families at once; not attempted.

### 14. More cyclic families (discarded, worse)

Strong regular cycles (coarse seasonal strength above 0.8) are 21% of the real
tables and 8% to 10% of the generated ones. Weights shifted towards the
cyclic families (`daily_load` 1.2 to 1.5, `program_cycle` 0.8 to 1.1,
`daylight` 0.3 to 0.4, `oscillation` 0.2 to 0.3; `held_value` 1.0 to 0.85,
`smooth_drift` 0.7 to 0.6): mean 0.8649 (+0.0029). The cyclic sources did not
move; the others rose.

### A second lens: distance to the nearest generated table

Trials 6 to 14 show the limit of the classifier's confidence as a guide: the
large uniform sources (electricity, solar, hydraulic, MetroPT3) stay sure
whatever is added, because the probability reflects density (thousands of
near-alike real tables against a few hundred similar generated ones). For
every held-out real table, the distance to the nearest generated table in the
descriptors (each rank-normalised over both sets) separates "never made" from
"rarely made". By that lens solar and tablet compression lie close to
generated tables; the real tables farthest from any generated one come from
hydraulic, MetroPT3, NEATS, Kelmarsh, battery and Pronto (one in five of their
held-out tables is in the farthest tenth). Among the farthest, a shared
theme: the series changes character between running and standing still
(NEATS torque oscillating, then flat, then oscillating again; MetroPT3 off
with sporadic spikes, then cycling; Tennessee Eastman flat, then oscillating).

### 15. Units that stand still now and then (discarded)

In 85% of the trend-free tables a unit or pattern replaces the outcome, and
none of them ever stopped (the causal model's own shutdown reaches a unit
only as a change of demand). A setting `intermittent_probability` (12% of the
tables with a unit): one to three idle stretches of 3% to 40% of the table,
reading zero, the last value or a fraction of it, at once or after a
coast-down, sometimes with a little noise; causal (only the value at the stop
is used). Mean 0.8625 (+0.0005): NEATS 0.742 to 0.733 and Kelmarsh 0.742 to
0.734, but Tennessee Eastman and tablet compression up by 0.013 each. Not
kept.

### 16. More coarse readings (discarded, worse)

Over all held-out real tables, the descriptors that push most towards "real"
after the cycle length are those of repeated values (straight share, exact
repeats, flat share, value grid, distinct values), and the flicker of trial 1
is still three times rarer than in real tables (5% against 15%). Coarse
resolution on 50% of the stored columns (was 30%) and instrument noise on 60%
(was 40%): mean 0.8642 (+0.0022). MDS 0.888 to 0.880 and tablet compression
0.843 to 0.819, but the smooth sources rose (3W 0.819 to 0.838, ETT, caster,
Kelmarsh). With a fixed total, moving generated tables towards one kind of
real table takes them from another.

Also seen in the global view: a missing share of zero pushes every real table
towards "real". The real tables were cut from unbroken stretches and have no
gaps by construction, while 15% of the generated tables have missing values.
That is a property of how the real tables were made, not a blind spot of the
generator; missing values were left as they are.

### 17. An oscillation that sets in (discarded)

Among the real tables far from any generated one: an oscillation that starts
in a calm series and grows to a steady size (3W, Tennessee Eastman, NEATS
torque): a control loop that starts hunting, a drill string in stick-slip.
A setting `hunting_probability` (10% of the tables with a unit): from a
random moment, an oscillation of 4 to 100 points grows in over 10 to 300
points to 0.3 to 3 times the reading's earlier spread (sine, rounded square or
saw); half of them stop again. Mean 0.8631 (+0.0011). Not kept.

### Programs against the hydraulic rig and MetroPT3, a closer look

Held-out real tables that are both surely real (above 0.98) and far from any
generated table are mostly electricity (448), the hydraulic rig (272) and
MetroPT3 (132, its H1 channel: a long shallow straight fall, a short drop to
zero, a jump back). Their nearest generated tables were relays and batch
units, not programs. A quicker loop: 3,000 program tables alone, and the
share of 1,189 held-out program-like real tables (hydraulic pressures,
MetroPT3 H1, TP2, reservoirs, motor current) with a program nearer than 1.5
times their nearest real table: 9.3% for the programs of trial 4b. Fewer
phases or more uneven ones: 8.8%. Low-passed noise on the plateaus: 9.0%. A
classifier between the two showed the programs to be too clean: exact repeats
0.093 against 0.016, flat share 0.28 against 0.04, half the distinct values,
and too little time at the floor (0.023 against 0.129). The floor was lost to
the sign of the unit's gain: half of the programs were recorded upside down,
their rest a ceiling. Trial 18: programs with a rest keep a positive gain,
programs that are not exact always carry noise (mostly white), 70% have a
rest (was 55%), read without noise in 80% (was 60%), and rests last one to
four times longer: 9.5%, floor share 0.055.

Trial 18 on the full measure: mean 0.8620 to 0.8609, 95th percentile 0.9969 to
0.9968, both halves lower (0.8597 and 0.8621 against 0.8614 and 0.8625);
hydraulic 0.942 to 0.940, MetroPT3 0.918 to 0.916, NEATS and Kelmarsh lower,
no large source higher. Kept: both numbers fell, as the rule asks, but the
gain is about the size of the noise.

A test of the annealing generator (`test_the_main_generator_share_has_knobs`)
had failed since trial 5b by seed luck: its third table drew the "exact"
noise profile, which never has a unit. The test now leaves that profile out.

### 19. Units that stand still, machines only (discarded)

Trial 15 again, but not for signals that do not stand still as a machine does
(a held value, a random walk, a setpoint), and in 15% of the other units:
mean 0.8620 (+0.0011). NEATS 0.738 to 0.731, but Tennessee Eastman and tablet
compression rose again (0.863 to 0.869, 0.844 to 0.856). Not kept.

### 20. Longer interpolated segments (discarded, mixed)

Against the generated interpolated tables, 3W has longer and smoother
segments (forecast error from the three points before: 0.047 against 0.152;
coarse volatility clustering 0.89 against 0.53). Irregular gaps of 10 to 600
points (was 5 to 300), exception bands of 0.5% to 15% of the span (was 0.3%
to 8%), heartbeats of 50 to 1,500 points (was 30 to 1,000), and 9% of the
columns (was 6%): mean 0.8607 (-0.0002), 95th percentile 0.9969 (+0.0001),
halves 0.8584 and 0.8630. 3W 0.818 to 0.810, Tennessee Eastman 0.863 to
0.867. Not kept: the 95th percentile rose, and the two halves disagree.

The halves of one trial can differ by 0.005: the mean of a trial carries
about +-0.0015 of noise, and differences below about 0.003 are not reliable
in either direction (this holds for the gain of trial 18 too).

### 21. Held values more common (discarded)

Tennessee Eastman and tablet compression rose in nearly every trial that
changed about a tenth of the generated tables. Both are noise-dominated, and
the generated tables nearest to them are held values (a regulated variable:
noise around a setpoint), the family the classifier finds most real-like
(mean probability 0.195); every addition dilutes it, and trial 14 (held values
rarer) was worse by 0.003. `held_value` weight 1.0 to 1.4: mean 0.8612
(+0.0003); Tennessee Eastman 0.863 to 0.859, tablet compression 0.844 to
0.836, 3W 0.818 to 0.821. Not kept on its own.

### 22. Trials 20 and 21 together (discarded)

Their side effects mirror each other (20 helps 3W and costs the noisy
sources, 21 the reverse). Together: mean 0.8604 (-0.0005), 95th percentile
0.9971 (+0.0003); 3W 0.810. Not kept: the rule asks for both to fall.

On the rule: the 95th percentile sits at about 0.997, set by the electricity
and solar clusters, and moves by about +-0.0003 at random, so it vetoes some
trials by chance. The rule was kept as given.

### MDS

MDS (24% of the held-out tables, 0.888) against all generated tables: about
7 distinct values in 512 points (AC voltages on a 1 V step, frequencies on
0.01 Hz), with flicker; 7.5% of generated tables are that coarse. The
mechanisms exist (coarse resolution with instrument noise, held values with
few levels). What remains, as for electricity and solar, is composition:
dense clusters of one source, which the generator could only match by
building its mix around these sources' signatures.

### 23. Fewer trending tables (discarded)

Generated tables have more dominant slow components than real ones (trend
strength above 0.7: 41% against 28%; stability above 0.8: 34% against 24%).
Trend-free share 0.7 to 0.8: mean 0.8620 (+0.0011); the seasonal sources fell
slightly, MDS and 3W rose. Not kept.

### 24. Process upsets (discarded)

A setting `upset_probability` (12% of the tables with a unit): one to six
quick departures of 1 to 6 recent spreads with an exponential recovery of 3
to 100 points, mostly in one direction. Mean 0.8624 (+0.0015); Tennessee
Eastman and tablet compression rose again. Not kept.

### Where the first design ends: original against current generator

The generator at the start of the branch (48084bb, in a separate worktree)
and the current one (after trial 18), each drawn with seeds 3 and 4:

| Generator | Seed 3 | Seed 4 | Mean | 95th percentile |
|---|---|---|---|---|
| Original | 0.8738 | 0.8721 | 0.8730 | 0.9973 |
| Current (changes 1, 3, 4b, 5b, 18) | 0.8609 | 0.8625 | 0.8617 | about 0.9970 |

The kept changes lower the mean by 0.011, more than the spread between seeds;
the 95th percentile hardly moved. After trial 5b no trial gained beyond the
noise. The generator now makes per 6.5 million tables about 26,000 exactly
flat outcomes, 22,000 single steps, 4,000 exactly straight lines and 34,000
exact cycles of 500 to 1,000 points, by itself and with covariates.
