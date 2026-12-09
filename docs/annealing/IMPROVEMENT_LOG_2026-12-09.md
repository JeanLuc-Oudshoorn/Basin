# Improving Basin on the development set: what was tried on 8 and 9 December 2026

One night of trials on the development set (8,125 cases cut from 8,628 real
recorded tables, built to resemble the NASA benchmark; see
[src/13_dataset_similarity/README.md](../../src/13_dataset_similarity/README.md)).
Every decision below was taken on the development set. The NASA benchmark
was looked at once, at the end, with the candidates already fixed.

How the tables, recipes and tools work is in
[src/10_annealing/README.md](../../src/10_annealing/README.md). This page is
the record: what was tried, in which order, and what came of it.

## Where Basin stands now

Scores are against the naive forecast (1.0 = as good as repeating the last
value; lower is better). "Median case" is the typical case: the median of a
case's error over naive's, per group, averaged over the 14 groups. "Run off"
counts forecasts with more than ten times naive's error. Basin's rows are
with the guardrails on unless they say otherwise.

Development set:

| Model | nMASE | nCRPS | Median case | Run off |
|---|---|---|---|---|
| Chronos-3 small | 0.698 | 0.585 | 0.744 | 55 |
| **Basin, round 2, 50% of the way to the level-shift run** | **0.701** | **0.541** | **0.763** | **38** |
| Basin, round 2 | 0.703 | 0.543 | 0.764 | 66 |
| Timestral | 0.705 | 0.540 | 0.752 | 29 |
| TimeH2O | 0.706 | 0.542 | 0.758 | 29 |
| Basin, round 1 line (one-way processes, 30% repeating programmes) | 0.710 | 0.548 | 0.777 | 34 |
| Basin, round 1 | 0.721 | 0.563 | 0.787 | 49 |
| Chronos-2 | 0.723 | 0.552 | 0.778 | 109 |
| Basin, round 1, without the guardrails (where the night started) | 0.725 | 1.332 | 0.787 | 74 |
| Basin, round 2, without the guardrails | 0.777 | 0.594 | 0.763 | 91 |

NASA benchmark (4,985 cases; the other models' forecasts are those of the run
of 8 December, Basin's were made with the weights named):

| Model | nMASE | nCRPS | Median case | Run off |
|---|---|---|---|---|
| Chronos-3 small | 0.737 | 0.527 | 0.720 | 34 |
| Timestral | 0.739 | 0.527 | 0.729 | 31 |
| Basin, a third each of round 2 and its two runs | 0.767 | 0.552 | 0.781 | 33 |
| Basin, round 1 line | 0.767 | 0.554 | 0.785 | 33 |
| **Basin, round 2, 50% of the way to the level-shift run** | **0.767** | **0.552** | **0.783** | **35** |
| TimeH2O | 0.776 | 0.549 | 0.749 | 33 |
| Basin, round 1, without the guardrails (the result reported so far) | 0.781 | 0.685 | 0.792 | 78 |
| Basin, round 2 | 0.783 | 0.560 | 0.788 | 65 |
| Basin, round 1 | 0.784 | 0.564 | 0.797 | 58 |
| Chronos-2 | 0.803 | 0.566 | 0.783 | 78 |
| Basin, round 2, without the guardrails | 0.813 | 0.585 | 0.787 | 84 |

What the NASA look says, without anything having been chosen on it:

- The gains carry over. From the round-1 result reported so far to the lines of
  this night: nMASE 0.781 to 0.767, nCRPS 0.685 to 0.552, forecasts that run
  off 78 to about 34. Basin moves past TimeH2O on nMASE and is level with it
  on nCRPS. Chronos-3 and Timestral stay well ahead.
- The development set overrates round 2. There, round 2 with guardrails is
  0.019 better than round 1 with guardrails; on NASA the two are equal
  (0.783 and 0.784). The same holds for the two fine-tuned lines: 0.010
  apart on the development set, equal on NASA. Round 2 learned to copy long
  programmes (the hydraulic rig, electricity meters), and the development
  set has many of those; the NASA data has few.
- The guardrails do what they were made for (nCRPS, forecasts that run off)
  and leave nMASE about where it was. One NASA group gets worse with them
  (`igbt_aging`, 0.648 to 0.761 for round 1) and one better (`mosfet_aging`,
  1.215 to 1.131). Which rule costs `igbt_aging` was not looked into: doing
  so would be tuning on the benchmark.
- The typical case is still Basin's gap on NASA (0.78 against 0.72 to 0.75),
  as on the development set.

## The trials in order

All fine-tuning runs are one epoch on 50,000 tables at a learning rate of
5e-5 that falls to zero (about 20 to 30 minutes of training). "x% of the
way" is `average_weights.py`: the weights between the start and the run.

| # | What | Start | Development set: nMASE / nCRPS / median case / run off | Kept |
|---|---|---|---|---|
| | Round 1, no guardrails | | 0.725 / 1.332 / 0.787 / 74 | |
| | Guardrails (reach, sign, hold) | round 1 | 0.721 / 0.563 / 0.787 / 49 | yes, `fc17294` |
| 1 | 22,000 one-way processes in the set | round 1 | 0.713 / 0.550 / 0.781 / 34 | yes, `c823913` |
| 2 | A second epoch of the same, fresh tables | trial 1 | 0.714 / 0.551 / 0.780 / 28 | no: nothing gained |
| 3 | 15,000 repeating programmes | trial 1 | 0.712 / 0.551 / 0.779 / 49 | only at 30% |
| | 30% of the way to trial 3 | trial 1 | 0.710 / 0.548 / 0.777 / 34 | yes, `7def94b` |
| 4 | Programmes that run at irregular times, or once | round-1 line | 0.713 / 0.555 / 0.776 / 63 | no |
| 5 | Level shifts | round-1 line | 0.713 / 0.550 / 0.778 / 35; at 50%: 0.711 / 0.548 / 0.777 / 33 | no: nothing gained |
| 6 | Loss counted against the series' step instead of its spread | round-1 line | 0.711 / 0.550 / 0.777 / 47 | no |
| | Round 2 with the guardrails | | 0.703 / 0.543 / 0.764 / 66 | |
| 7 | 22,000 one-way processes (the set of trial 1) | round 2 | 0.705 / 0.545 / 0.768 / 34; at 50%: 0.702 / 0.542 / 0.764 / 43 | yes, `b94a1c6` |
| 8 | Repeating programmes (the set of trial 3) | trial 7 at 50% | at 30%: 0.701 / 0.541 / 0.763 / 45 | no: within noise |
| 9 | 12,000 level shifts (the set of trial 5) | round 2 | 0.703 / 0.544 / 0.767 / 32; at 50%: 0.701 / 0.541 / 0.763 / 38 | yes, `803315d` |
| 10 | 8,000 level shifts and 6,000 tables of short dips that come back | round 2 | 0.709 / 0.553 / 0.773 / 22; at 50%: 0.702 / 0.540 / 0.766 / 35; at 30%: 0.700 / 0.539 / 0.763 / 40 | no: the same as trial 9 within noise |
| 11 | 9,000 repeating programmes and 8,000 level shifts in one set | round 2 | 0.706 / 0.548 / 0.768 / 29; at 50%: 0.700 / 0.540 / 0.764 / 36 | no: the same as trial 9 within chance (see below) |

Tried without training, on the forecasts or the inputs:

| What | Result | Kept |
|---|---|---|
| Weights between round 2 and the round-1 line | worse than either (0.710 to 0.718, about 100 run off) | no |
| A third each of round 2, trial 7 and trial 9 | 0.701 / 0.541 / 0.763 / 34: the same within noise | as an alternative |
| The whole history standardised with the scale at its end | 0.772, 135 run off | no |
| A shorter or more tolerant hold rule | fewer run off, nMASE and the median case worse | no |
| Holding the new level after a single step in the history | round 2: 0.701, 49 run off, median case 0.768 (worse) | no |
| A wider or narrower reach of the guardrails (0.5 to 5) | within 0.0005 from 1 to 5 | no |
| Smoothing the forecast over 3, 5 or 9 points | worse everywhere, noisy cases included | no |
| A 5% narrower band | nCRPS 0.0007 better | no: too small |
| Averaging the forecasts with and without covariates and of the mirrored series | 0.699, at three times the cost; the median case does not move (0.763) | no |
| Adding to the forecast the error Basin made when forecasting the end of the history from 16 to 112 points earlier | worse at every share (a quarter of the error from 16 points earlier: 0.705) | no |
| Scaling the forecast's move away from the last value by how much of such a move came true at the end of the history | 0.701 to 0.703, median case 0.764 to 0.780; fewer run off | no |
| The forecast's move away from the last value made 2% to 10% larger, or 5% smaller | worse (0.702 to 0.722) | no |
| A reach of the guardrails that lets a slope already under way continue | nMASE 0.0002 to 0.0006 and nCRPS 0.0004 to 0.0006 better on each of four sets of weights | no: too small here (see "The guardrails, rule by rule") |

## What was learned

1. **Where round 1 lost.** 72% of its distance to the three best models lay
   in 1,211 cases they forecast very well (error under a quarter of
   naive's), most of them without a season: ramps, curves that settle,
   plateaus. Basin followed such a line for some thirty points and fell back
   to an earlier level. The training generator's series nearly always come
   back; tables that do not (one-way processes) closed half of the distance
   in one epoch.
2. **Why this is hard for Basin in particular.** A patch is standardised with
   the mean and spread of everything before it. In that view a straight ramp
   looks like a level line, and a level stretch after a step looks like a
   slow fall back to the old level. The model has to undo this in its head.
   Changing it at forecasting time alone does not work (the model was
   trained on that view); it would have to be changed before a training
   round.
3. **Every short fine-tune costs a little everywhere and more forecasts run
   off; the weights part of the way keep the gain.** This held for every
   run: at full strength the typical case or the count of forecasts that run
   off got worse, at 30% to 50% both were as good as or better than the
   start.
4. **Tables teach what they contain, literally.** Exact cycles made the
   model expect any shape seen once to come again. Programmes with rests
   made it expect the level before a step to return. Level shifts that never
   return undid the second on round 2.
5. **The forecasts that still run off are of one kind:** a step ten to sixty
   points before the forecast starts, a level line since, and a forecast
   that goes back towards the old level. Naive is exact there. About 30 of
   them remain whatever was tried; rules that hold the level by force
   remove some and cost the typical case more.
6. **What remains is the typical case.** In the groups where Basin's median
   case trails, Basin and Timestral each win about half of the cases; there
   is no single pattern left to add tables for. Round 2 moved the median
   case from 0.787 to 0.764 with 1.5 million updates, the night's runs moved
   it by 0.001 to 0.01.
7. **All of the remaining distance is in the cases that are easy to
   forecast.** Summed over the groups, the best weights are now ahead of the
   mean of Timestral, Chronos-3 and TimeH2O (by 0.017). They trail only in
   the 1,211 cases the others forecast with less than a quarter of naive's
   error (by 0.061; Basin's error is 1.4 to 1.6 times theirs, and it beats
   each of them in one case of four or five), and lead where the others do
   worse than naive (by 0.069). In those easy cases the forecast has the
   right shape: it moves as much as the truth does, like the others'. It
   sits slightly off the level, about twice as far as theirs (on clean
   repeating series a median of 0.14 to 0.20 of a typical step against 0.07
   to 0.11), and 69% of the distance is in the second half of the forecast.
   Averaging several forecasts of the same case does not remove it, and
   Basin's error on the end of the history does not predict it.
8. **Which tables help the easy cases.** At full strength the runs on
   one-way processes, level shifts and dips make the easiest cases worse
   (Basin's error there against its start: median 1.07 to 1.19). Repeating
   programmes make them better (median 0.955, better in 63% of the cases)
   and cost elsewhere through forecasts that run off.
9. **More of the same training would not close it overnight.** Round 2's
   own validation error fell by 6.5% in its first 150,000 updates and by
   another 3.4% over the 1.3 million after that: 0.27% per 100,000 updates
   at the end. A night is 100,000 to 200,000 updates.

## What the development set can and cannot tell

**Chance over cases.** The cases were drawn again with replacement within
each group, 2,000 times; the table gives the difference between two sets of
weights and the range that holds 90% of the draws. A range that includes
zero is not a difference.

| Compared | nMASE | nCRPS | Median case | Run off |
|---|---|---|---|---|
| Trial 1 against round 1 | -0.008 (-0.013 to -0.004) | -0.013 (-0.018 to -0.010) | -0.005 (-0.012 to -0.001) | -15 (-25 to -6) |
| Round-1 line against trial 1 | -0.003 (-0.004 to -0.002) | -0.002 (-0.003 to -0.001) | -0.004 (-0.008 to -0.001) | 0 (-4 to 4) |
| Round 2 against round 1 | -0.019 (-0.028 to -0.011) | -0.020 (-0.028 to -0.015) | -0.022 (-0.029 to -0.015) | |
| Trial 7 at 50% against round 2 | -0.001 (-0.006 to 0.004) | -0.001 (-0.005 to 0.002) | -0.001 (-0.005 to 0.003) | -23 (-32 to -15) |
| Trial 9 at 50% against round 2 | -0.002 (-0.009 to 0.003) | -0.002 (-0.006 to 0.002) | -0.001 (-0.005 to 0.002) | -28 (-38 to -19) |
| Trial 9 at 50% against trial 7 at 50% | -0.0013 (-0.0029 to -0.0002) | -0.001 (-0.003 to 0.001) | -0.001 (-0.004 to 0.003) | |
| Trial 11 at 50% against trial 9 at 50% | -0.0009 (-0.0025 to 0.0005) | -0.0013 (-0.0031 to 0.0002) | 0.001 (-0.003 to 0.004) | -2 (-9 to 4) |

On the round-1 line every step is a real gain. On the round-2 line the one
real effect is that fewer forecasts run off; the changes in nMASE, nCRPS and
the median case between round 2 and its fine-tuned weights, and between one
such run and the next, are within chance. The search on the round-2 line
has come as far as this set of cases can show.

**Cases with and without covariates.** 1,332 of the 8,125 development cases
(16%) have no covariates; of the 4,985 NASA cases 15 have none. (This
compares what the models are given, not how they score.) Basin's place on
the development set rests on those 1,332 cases:

| Development cases | Chronos-3 | Timestral | Basin (best) | TimeH2O | Basin, round 1 |
|---|---|---|---|---|---|
| with covariates (6,793): nMASE | 0.664 | 0.670 | 0.672 | 0.674 | 0.690 |
| with covariates: median case | 0.724 | 0.732 | 0.749 | 0.744 | 0.764 |
| without (1,332): nMASE | 0.740 | 0.755 | 0.718 | 0.725 | 0.744 |
| without: median case | 0.746 | 0.739 | 0.752 | 0.731 | 0.768 |

On the cases with covariates the order of the models is the order on NASA,
and Basin's typical case trails by about as much as there. These 6,793 cases
are the better yardstick for NASA; the scripts of the night scored all
8,125.

It is not the covariates themselves. Each model was run on these cases with
and without them (Chronos-3 and Timestral without covariates were run for
this; TimeH2O is never given them):

| With covariates given against not given | nMASE | Median case | Better with them in |
|---|---|---|---|
| Basin (best weights) | 0.672 against 0.678 | 0.749 against 0.754 | 50% of cases |
| Timestral | 0.670 against 0.673 | 0.732 against 0.738 | 54% |
| Chronos-3 | 0.664 against 0.679 | 0.724 against 0.737 | 56% |

Nobody gains much. Chronos-3 gains most (2%); Basin gains as much as
Timestral on nMASE and a coin's toss per case. Without covariates for
anyone, Basin's median case on these cases is still 2% behind the other two
(0.754 against 0.738 and 0.737). What sets these cases apart is the kind of
series (the sources that record several signals at once), and on those
Basin's typical forecast is a little less exact.

## The guardrails, rule by rule

On the best weights, reach and sign change the median forecast in 139 cases:
111 get better, 28 worse, and on nMASE the two cancel (summed over the
groups -0.014 and +0.014). Their benefit is in the quantiles (nCRPS better in
581 cases, worse in 80). The cases they make worse are of one kind: a slope
that began shortly before the forecast starts, after a level stretch. The
history's range is then small, the truth runs on beyond one range of it,
and the forecast, which followed it, is cut off. One case is of another
kind: a history above zero and a truth that goes below.

Hold fires on 94 cases; 75 get better and 17 worse (-0.004 summed over the
groups). The worse ones are signals that had not
moved for 32 points and then did.

A reach that also allows the last value plus the net slope of the last 32
points times the lead removes most of the first kind. On this set it is
worth 0.0002 to 0.0006 nMASE, the same on four sets of weights, which is too
little to adopt on its own. It is the natural thing to try for the NASA
group that the guardrails make worse (`igbt_aging`, signals that drift
beyond the range of their history), but looking there is a decision about
the benchmark and was left open.

## Which weights to use

| Weights | Folder on the training machine | For |
|---|---|---|
| Round 2, 50% of the way to the level-shift run | `results/model/annealing/r2_shifts_050` | the best on the development set |
| A third each of round 2, trial 7 and trial 9 | `results/model/annealing/soups/r2_t79_067.pt` (a model file only) | the same scores, fewest forecasts that run off |
| Round 1 line | `results/model/annealing/curves_cycles_030` | the same on NASA as the two above; behind on the development set |

Each of the first and the third folder has a `config.json`, so
`--config results/model/annealing/r2_shifts_050/config.json` runs the holdout
test or a benchmark on those weights. The weights are not in git; the
recipes that make them are (`configs/annealing/process_curves.json`,
`process_cycles.json`, `process_curves_round2.json`,
`level_shifts_round2.json`, and the `average_weights.py` commands in the
README of `src/10_annealing`).

### A check on random walks

Tables of processes that go one way could teach a model to see a direction
in a series that has none. FakeBench-TS (stage 9) measures that: on a random
walk the best forecast is the last value. A trial run on 5,000 of its walks
(`--limit 5000`, Basin with the guardrails; nothing uploaded):

| Weights | RMSE against naive (95% interval) | Quantile loss against the true quantiles | 80% band holds |
|---|---|---|---|
| Round 1 | 1.047 (1.037 to 1.057) | 1.064 | 74.1% |
| Round 1 line | 1.033 (1.024 to 1.042) | 1.047 | 75.2% |
| Round 2 | 1.019 (1.012 to 1.026) | 1.042 | 73.9% |
| Round 2, 50% of the way to the level-shift run | 1.019 (1.012 to 1.026) | 1.035 | 76.8% |

Neither line lost anything there against the weights it started from; both
are a little better, and the band of the round-2 line has the right width
(0.99 of the true one against 0.93). This is the one comparison of the two
lines that was not chosen on the development set, and it favours the
round-2 line. The holdout test was not run on the new weights.

## What could come next

- **A training round with the new tables in the corpus.** One-way processes
  and level shifts are now 44% and 24% of a 50,000-table set for one epoch.
  In a full round they could be a few percent of the corpus and be learned
  without the side effects of a short, strong fine-tune.
- **Standardisation.** The running mean and spread (point 2) are the likely
  reason Basin needs many examples for a ramp or a step. A scale that also
  tells the model where the series stood (for example the first difference,
  or the position of the last value within the recent range, as extra
  inputs) is a change to the pipeline and needs a training round.
- **The development set against NASA.** It ranks the models as NASA does,
  but it rewards copying long programmes more than NASA does. Fewer cases
  from the hydraulic rig and the electricity meters, or a weight per source,
  would bring the two closer. This was seen on NASA and is therefore a
  change to make once and then leave.
- **Score the development set on its cases with covariates**, or weight the
  cases so that covariate counts and history lengths occur as in the NASA
  cases (NASA also has 623 histories of 2,048 points; the development set
  has none over 1,024, because the real tables are at most 2,056 rows
  long). Both are choices about inputs and need no NASA result.
- **More cases.** With 8,125 cases a difference of 0.002 between two sets
  of weights cannot be told from chance. The real tables hold 72,000 tables
  against the 8,628 used.
