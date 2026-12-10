# Improving Basin on the development set: what was tried on 8 and 9 December 2026

One night of trials on the development set (8,125 cases cut from 8,628 real
recorded tables, built to resemble the NASA benchmark; see
[src/13_dataset_similarity/README.md](../../src/13_dataset_similarity/README.md)).
Every decision below was taken on the development set. The NASA benchmark
was looked at once, at the end, with the candidates already fixed.

The day after, the development set was given a long-history part and the
work went on with it; that is the section "Long histories" below. The
sections after it ("Real data and sources the model has not seen", "Fast
oscillations", "A third pre-training round") are of the evening of
9 December and later.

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
| 12 | 10,000 full-length tables of cycles up to 1,832 rows long, with the earlier tables | round 2 | 0.706 / 0.547 / 0.768 / 32; at 50%: 0.701 / 0.540 / 0.763 / 42 | no: see "Long histories" |
| 13 | A test, not a candidate: one epoch on 30,000 repeating programmes read without noise, and on nothing else | round 2 | 0.766 / 0.600 / 0.776 / 158 (expected of a set with one kind of table) | no: the copying it was to make exact hardly moved (see "Long histories") |
| 14a | The epoch of trial 13 with a change to the model: every temporal attention layer also reads each patch as it entered the model | round 2 | 0.752 / 0.590 / 0.775 / 139 | no: copies as exactly as trial 13, no more |
| 14b | 14a with a learning rate 20 times higher for the new path | round 2 | 0.732 / 0.580 / 0.774 / 119 | no: the new path was in use and the copying no more exact; the change to the model was not kept |
| 17 | The set of trial 9 with 8,000 tables of fast cycles (2.1 to 12 rows per turn) added | round 2 | 0.705 / 0.545 / 0.768 / 35; at 50%: 0.701 / 0.540 / 0.764 / 40 | no as weights: the same as trial 9 within chance; the tables went into the third round (see "Fast oscillations") |
| 18 | A test, not a candidate: one epoch at 1e-4 on 32,000 tables of fast cycles and 5,000 generator tables | round 2 | 0.732 / 0.559 / 0.795 / 127 (expected of a set with one kind of table) | no: it showed that the model can learn fast oscillations (see "Fast oscillations") |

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
| Where the history repeats with a period, the forecast replaced by the repeat (the mean of the points one, two and three periods back) | 0.7005 to 0.7006 where the repeat is used on few cases, worse on more | no |
| The same repeat blended into Basin's forecast at 25% or 50% | worse at every rule (0.701 to 0.765) | no |
| On long histories, the mean of the forecasts from 1,936 and from 1,024 points | 0.554 against 0.545 from 1,936 alone (the 3,163 long cases) | no |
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

## Long histories

**The gap in the development set.** 623 NASA cases have 2,048 points of
history. The development set gave the 931 real tables chosen for them at
most 1,024 points, because no real table is longer than 2,056 rows and a
case needs 112 more to forecast. Many real tables are adjacent pieces of one
longer recording (same stretch and outcome in `tables.parquet`, `first_row`
following on), so a table joined to the piece before it gives the full
2,048 points.

**The long part.** `src/13_dataset_similarity/development_long.py` gives
every NASA case with 2,048 points a real table of its own among the 35,030
that can give 1,936 points or more, and another among the 12,025 that can
give 2,048, chosen as the development set chooses (smallest total distance
over the 56 descriptors, no table twice). 873 cases come of it, 552 with
2,048 points and 321 with 1,936, written to
`data/05_benchmarks/development_real_v5_long`. Version 2 of the development
set is the 8,125 cases without those 931, plus these 873: 8,067 cases, with
history lengths about as often as in the NASA cases. 363 of the 873 have no
covariates (42%, against 16% before and hardly any on NASA); the choice of
tables was left as it is and the cases with covariates are scored apart.

| Model | Version 2: nMASE | Median case | Long part: nMASE | nCRPS | Median case |
|---|---|---|---|---|---|
| Chronos-3 small | 0.705 | 0.745 | 0.647 | 0.537 | 0.715 |
| **Basin, round 2, 50% of the way to the level-shift run** | **0.708** | **0.764** | **0.677** | **0.566** | **0.759** |
| Basin, round 2 | 0.709 | 0.766 | 0.681 | 0.570 | 0.763 |
| TimeH2O | 0.711 | 0.757 | 0.649 | 0.541 | 0.702 |
| Timestral | 0.712 | 0.751 | 0.653 | 0.538 | 0.713 |
| Basin, round 1 line | 0.718 | 0.777 | 0.705 | 0.578 | 0.765 |
| Basin, round 1 | 0.728 | 0.788 | 0.744 | 0.632 | 0.780 |
| Chronos-2 | 0.733 | 0.779 | 0.733 | 0.605 | 0.780 |

On the long part Basin trails the three by 0.025 to 0.03 in nMASE and by
about 0.05 in the median case: the picture of the NASA benchmark, which the
development set did not show before. Round 2 closed most of what round 1
left there (0.744 to 0.681); the fine-tuned weights add little. By source
the distance is largest in electricity meters (Basin's error 1.19 times the
others'), a battery source and the hydraulic rig (programmes about 1,000
points long, of which the others forecast the next move and Basin holds the
level), a rolling mill and tool vibration.

**The same cases from shorter and longer histories.** 3,163 development
cases whose table holds 1,936 points before the forecast, the target only:

| History | Basin (best) | Timestral | Chronos-3 | TimeH2O |
|---|---|---|---|---|
| 256 points | 0.702 | 0.690 | 0.713 | 0.698 |
| 512 | 0.617 | 0.632 | 0.623 | 0.636 |
| 1,024 | 0.572 | 0.556 | 0.562 | 0.575 |
| 1,936 | 0.545 | 0.509 | 0.516 | 0.510 |

Every model gains from more history; Basin gains least beyond 1,024 points
(error at 1,936 over error at 1,024: 0.965, the others 0.93 to 0.95). Over
half of its distance at 1,936 points is in the 377 cases where the longer
history cuts the others' error by a fifth or more.

**What was ruled out.** In training a table is one chunk of at most 128
patches and one more to forecast, and leads beyond the chunk are masked: at
123 to 128 patches of history (1,953 to 2,048 points) the forecast beyond
its first points was never trained. On 2,000 made-up series of 2,160 points
this does no harm: Basin's error from 2,048 points is 0.989 of its error
from 1,936, block by block of the forecast. The drift of the mean and
spread each patch is standardised with (the model is not told either) does
not explain the inexactness below.

**How far back a model copies.** Made-up series that repeat a random
programme of levels and ramps exactly; error over naive's with 1,936 points
of history (copying the values one period back gives 0.02 to 0.08):

| Period (points) | Basin, round 1 | Basin, round 2 | After trial 12 | Timestral | Chronos-3 | TimeH2O |
|---|---|---|---|---|---|---|
| 150 | 0.10 | 0.09 | 0.09 | 0.02 | 0.02 | 0.02 |
| 450 | 0.28 | 0.12 | 0.11 | 0.04 | 0.04 | 0.03 |
| 900 | 0.62 | 0.12 | 0.11 | 0.06 | 0.05 | 0.06 |
| 1,050 | 0.89 | 0.24 | 0.18 | 0.33 | 0.10 | 0.38 |
| 1,200 | 0.92 | 0.29 | 0.22 | 0.34 | 0.06 | 0.29 |
| 1,350 | 0.94 | 0.48 | 0.35 | 0.51 | 0.27 | 0.54 |
| 1,500 | 1.05 | 0.77 | 0.47 | 0.60 | 0.24 | 0.65 |
| 1,800 | 0.95 | 0.79 | 0.70 | 0.88 | 0.86 | 0.91 |

Two things show. Within 900 points Basin copies, since round 2, but three
to four times less exactly than the other three, at the first forecast
points as at the last, on level stretches as at jumps; cycle tables in a
fine-tune do not change that (0.089 to 0.086 at 150 points). Beyond 1,000
points, longer than any cycle of the generator, round 2 copies about as
well as Timestral and TimeH2O and only Chronos-3 does better. The configured
context lengths are 2,048 points for Basin, 8,192 for Chronos-2, 16,384 for
TimeH2O and 32,768 for Timestral and for Chronos-3: a long context is not
enough for it. The level-shift run lost some of this copying (0.38 and 0.81
at 1,200 and 1,350 points for the best weights), which the development set
without its long part could not show.

**Trial 12** put 10,000 full-length tables of cycles up to 1,832 rows long
in the set (a third read with heavy noise), from round 2. The copying
beyond 1,000 points improved (the table above). The real cases did not: on
version 2 the weights 50% of the way score 0.7085 against 0.7078 for the
best, on the long part 0.681 against 0.677 (difference 0.004, between
-0.006 and 0.013 over draws of the cases). By source the battery programmes
got better (their distance halved) and two other sources got worse by as
much. The run was stopped at this first check and its code not kept.

**Read from this:** what Basin lacks on long real histories is not the
reach of its copying. A training run with a longer context would buy that
reach more cheaply than trial 12 did, and neither benchmark has a history
over 2,048 points to use it on; it was not tried.

**The inexact copying is not a matter of training or of arithmetic.**

- Trial 13 (a test, not a candidate) trained one epoch on 30,000 repeating
  programmes read without any noise and on nothing else. The error on the
  exact programmes went from 0.089, 0.116 and 0.123 (periods 150, 450 and
  900) to 0.084, 0.110 and 0.108; the others stand at 0.02 to 0.06.
- The round-2 weights were run four ways on 180 exact programmes and 120
  clean cycles: on the 16-bit kernels they were trained with, and with
  pure-PyTorch blocks in 16, 32 and 64 bits. Error over naive's: 0.1139,
  0.1143, 0.1144, 0.1144 on the programmes and 0.0985, 0.0983, 0.0983,
  0.0983 on the cycles. The forecasts differ between precisions by 0.003 of
  a series' spread; the error is 0.04 to 0.06 of it.
- A period that is a whole number of 16-point patches is copied no more
  exactly than one that is not (0.058 to 0.113 against 0.055 to 0.097), so
  it is not the shifting of values within a patch.
- With the six temporal attention layers switched off the copying is gone
  (0.41 to 0.85 at every period): the look-up runs through them, not
  through the recurrent blocks.

Where the history does not repeat exactly, which is nearly all real data,
this exactness matters less: a rule that forecasts the repeat itself, or
blends it in, gains nothing on the development set (see the table of things
tried without training). It shows in the easiest real cases: on the long
part, in the 50 cases the others forecast best, Basin's error is three
times theirs.

**Inside the model.** Two measurements on the round-2 weights, on exact
repeats:

| Stream at a position | A patch's own values read from it (linear), error in model-space units |
|---|---|
| after the embedding | 0.002 |
| after block 4 | 0.016 |
| after block 8 | 0.022 |
| after block 12 | 0.038 |
| after block 16 | 0.069 |
| after block 20 | 0.113 |
| after block 24 | 0.121 |

A typical step inside a patch is 0.072 in these units. And where the last
position looks: the temporal attention after blocks 4 and 8 looks a fixed 3
to 5 patches back whatever the period; the heads that find "one period
back" and "the patch after that" (80% to 100% of their attention on it) are
in the layers after blocks 12, 16 and 20; the layer after block 24 looks at
its own position and the two before. So the model finds the place to copy
from only where the stream holds an inexact picture of what stood there.

**Trials 14a and 14b** tried the obvious remedy as a change to the model
followed by a fine-tune: every temporal attention layer got a second value
path that reads the patch embedding as it entered the model, weighted by the
same attention, written to the stream through a projection that starts at
zero (so the changed model starts as round 2; 7.1 million parameters more).
One epoch on the noise-free set of trial 13, in 14b with a learning rate 20
times higher for the new path. In 14b the new projections grew to about a
third of the size of the old ones, so the path was in use; the copying did
not get more exact (0.085, 0.116 and 0.116 at periods 150, 450 and 900,
against 0.084, 0.110 and 0.108 in trial 13). The code was not kept. Handing
the heads the exact values is therefore not enough in a short run: the
exactness is also lost somewhere between the look-up and the forecast, or
the look-up itself is not sharp enough. That is a question for the design
of a next model, with these probes as the measure; it is not something a
fine-tune of an evening settles.

## Real data and sources the model has not seen

**The question.** The NASA benchmark is made of sources Basin has not
trained on. Does a fine-tune on real tables help on such sources, or only on
the sources it is given?

**The test.** The 57 real sources were split into two halves (29 and 28
sources; 4,265 and 3,802 cases of development set version 2). One fine-tune
from round 2 was given the real tables of one half (32,002 or 39,997
tables) with 20,000 generator tables, 6,000 level shifts, 6,000 one-way
processes and 3,000 basic shapes, for one epoch; a second the other half.
Each was scored 50% of the way from round 2, against the best weights
(round 2, 50% of the way to the level-shift run, which saw no real table),
on the cases of the half it was not given and on those of its own half.
Differences with the range over 1,000 draws of the cases:

| Fine-tuned on | Cases of | nMASE | Median case | Long part, nMASE |
|---|---|---|---|---|
| half A | half B: not seen | -0.002 (-0.006 to +0.002) | -0.008 (-0.011 to -0.001) | +0.003 (-0.009 to +0.013) |
| half B | half A: not seen | -0.001 (-0.005 to +0.001) | +0.009 (-0.001 to +0.015) | -0.021 (-0.037 to -0.005) |
| half A | half A: its own | -0.014 (-0.026 to -0.008) | -0.022 (-0.031 to -0.015) | -0.032 (-0.051 to -0.013) |
| half B | half B: its own | -0.007 (-0.014 to -0.004) | -0.011 (-0.015 to -0.005) | -0.017 (-0.030 to -0.005) |

On its own sources a fine-tune gains clearly, and that is an upper bound:
the tables the cases were cut from were in the training set. On sources it
was not given it gains nothing that can be told from chance in nMASE, and
the median case moves once down and once up; the long part gains in one of
the two halves and not in the other. Source by source the error on
an unseen source stays within 2% of the best weights' for nearly all of
them, and a source of the same kind in the training half does not change
that: batteries not seen while five other battery sources were trained on
(1.00, 1.00, 0.99, 1.01 times the error), bearings (1.00, 1.01, 1.00),
milling (0.99, 0.99, 0.99).

**Cases from new sources.** Three datasets were added to the real tables on
9 December (docs/data_licenses/README.md): power transistors cycled until
they fail, a milling machine's drives once a second, and bearings run to
failure. No Basin weights were trained on them and no choice in this record
was made with them, which is the position of the NASA benchmark. Every table
of the three gives one case (the last 112 rows from the rows before, history
lengths drawn as they occur in the NASA cases): 612 cases, in
`data/05_benchmarks/development_new_sources_v1`, grouped by source.

| Model | nMASE | nCRPS | Median case | Transistors | Milling machine | Bearings |
|---|---|---|---|---|---|---|
| Chronos-3 small | 0.860 | 0.864 | 0.856 | 0.629 | 0.998 | 1.012 |
| Timestral | 0.874 | 0.804 | 0.845 | 0.655 | 0.998 | 1.021 |
| Basin, the best weights | 0.903 | 0.850 | 0.899 | 0.725 | 0.998 | 1.018 |
| Basin, round 2 | 0.905 | 0.848 | 0.909 | 0.726 | 0.998 | 1.021 |
| Basin, fine-tuned on real half A, 50% | 0.905 | 0.853 | 0.900 | 0.732 | 0.998 | 1.016 |
| Basin, fine-tuned on real half B, 50% | 0.904 | 0.853 | 0.888 | 0.729 | 0.998 | 1.016 |
| TimeH2O | 0.910 | 0.830 | 0.870 | 0.700 | 0.998 | 1.078 |

The two real-data fine-tunes are where the weights without real data are
(+0.002 and +0.001, between -0.005 and +0.008): a third test with the same
answer. Two of the three sources tell little: the milling machine's signals
second by second are forecast by no model better than by their last value,
and the bearing temperatures hardly better. The transistors separate the
models, and by kind of table they show where:

| Transistor tables | Cases | Chronos-3 | Timestral | TimeH2O | Basin (best) |
|---|---|---|---|---|---|
| Temperatures, two a second (a cycle of 16 rows) | 107 | 0.404 | 0.399 | 0.404 | 0.427 |
| Voltage and current, 50 a second (a square wave of 400 rows) | 43 | 0.614 | 0.659 | 0.728 | 0.751 |
| One row per cycle (the wear over the life) | 45 | 0.819 | 0.791 | 0.770 | 0.806 |

Basin forecasts the wear trends as well as the others and is behind where
the series repeats: the inexact copying of the section "Long histories",
here on recordings of the kind the NASA benchmark is made of.

**Read from this.** A short fine-tune on real tables teaches the model the
sources it is given; nothing of it reaches other sources, not even sources
of the same kind. For the NASA benchmark it promises nothing. For equipment
whose own recordings are in the training set it promises a clear gain
(0.007 to 0.014 in nMASE here, more on long histories). Whether real data
in far larger numbers of sources carries over, as it must for the models
trained on it, these tests cannot say.

## Fast oscillations

**A fourth new source.** The Hannover milling set (nine end mills worn to
the end of their life on three milling centres; docs/data_licenses) was
added to the sources no Basin weights have seen, read three ways: runs as
the machine control recorded them (500 values a second), pieces of the
cutting forces (25,000 values a second), and one row per run with the wear
over a tool's life. With it the cases from new sources are 2,534
(`data/05_benchmarks/development_new_sources_v2`; Hannover 1,922, milling
machine 358, transistors 195, bearings 59).

| Model | nMASE | nCRPS | Median case | Hannover | Transistors | Milling machine | Bearings |
|---|---|---|---|---|---|---|---|
| Chronos-3 small | 0.724 | 0.702 | 0.687 | 0.433 | 0.629 | 0.998 | 1.012 |
| Timestral | 0.740 | 0.671 | 0.715 | 0.450 | 0.655 | 0.998 | 1.021 |
| TimeH2O | 0.768 | 0.693 | 0.723 | 0.462 | 0.700 | 0.998 | 1.078 |
| Basin, the best weights | 0.781 | 0.719 | 0.814 | 0.506 | 0.725 | 0.998 | 1.018 |
| Basin, round 2 | 0.785 | 0.719 | 0.821 | 0.513 | 0.726 | 0.998 | 1.021 |

| Hannover tables | Cases | Chronos-3 | Timestral | TimeH2O | Basin (best) |
|---|---|---|---|---|---|
| Drive signals, 500 a second | 1,272 | 0.746 | 0.772 | 0.800 | 0.858 |
| the same, median case | | 0.554 | 0.624 | 0.601 | 0.821 |
| Cutting forces, 25,000 a second | 621 | 0.203 | 0.219 | 0.218 | 0.252 |
| One row per run (the wear over the life) | 29 | 0.582 | 0.515 | 0.548 | 0.585 |

**What Basin does on the drive signals.** In the steady cut the spindle
torque is an oscillation of 3.8 rows per turn (the spindle turns 133 times
a second). Basin's forecast of it dies out into the average within some
twenty rows; Chronos-3 and Timestral keep the oscillation going over all
112 rows. On the spindle torque of pieces that end in the cut Basin has
0.65 of naive's error, Chronos-3 0.17, Timestral 0.29. (A second, smaller
loss: where the tool leaves the block and the signal settles, Basin
sometimes forecasts a trend where the others stay level.)

**A probe.** 960 made-up oscillations (`fast_prepare.py` of the scratch
runners: a sine, a sine with noise of 20% of its size, two sines) with 2.3
to 24.6 rows per turn, forecast from 1,024 rows. Shown is how much of the
swing the median forecast still has in its second half (1: the oscillation
goes on; 0: a level line), for the median case:

| Rows per turn | 2.3 | 2.7 | 3.0 | 3.3 | 3.77 | 4.0 | 4.5 | 5.0 | 5.5 | 6.5 | 8 and more |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Basin, the best weights | 0.16 | 0.24 | 0.83 | 0.05 | 0.08 | 0.78 | 0.75 | 0.88 | 0.81 | 0.98 | 0.96 to 1.01 |
| Timestral | 0.69 | 0.70 | 0.97 | 0.87 | 0.83 | 0.99 | 0.88 | 0.98 | 0.92 | 0.97 | 0.97 to 1.00 |
| Chronos-3 small, TimeH2O | 0.99 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 to 1.00 |
| Basin, trial 17 (the full run) | 0.04 | 0.29 | 0.96 | 0.21 | 0.33 | 0.93 | 0.86 | 1.01 | 0.95 | 1.00 | 0.96 to 1.01 |
| Basin, trial 18 | 0.61 | 0.61 | 0.96 | 0.94 | 0.99 | 0.97 | 0.95 | 0.98 | 0.99 | 1.00 | 0.95 to 0.99 |

Basin loses an oscillation of fewer than four rows per turn unless a turn
takes a whole number of rows (the series then repeats row for row), and is
whole from 6.5 rows up. The generators explain it: the shortest cycle of
the basic shapes is 8 rows, the shortest season of the main generator 6.
Nothing Basin trained on turns faster.

**Trial 17.** `process_curves.fast_cycle_table` writes such oscillations:
2.1 to 12 rows per turn, in three tables of four not a whole number of
rows; in some a second oscillation runs along, the swing changes slowly or
the level drifts; three in ten are read with heavy noise. 8,000 of them
were added to the set of trial 9. At 50% of the way the weights are where
those of trial 9 are on every yardstick (development set version 2: 0.7081
against 0.7078, between -0.0010 and +0.0014; long part -0.005, between
-0.012 and +0.002; cases from new sources 0.7810 against 0.7813; Hannover
drive signals 0.857 against 0.858), and the probe moved little. The full
run moved it further (the table above), Hannover's drive signals to 0.850.
The right direction, far too little of it: no new weights.

**Trial 18: can the model learn it?** One epoch at the learning rate of
pre-training on 32,000 fast cycles and 5,000 generator tables, as a test
only. After 14 minutes of training the swing kept at 3.3 and 3.77 rows per
turn was 0.94 and 0.99 and at 2.3 and 2.7 rows 0.61, the level of
Timestral; the error at 3.77 rows fell from 0.68 of naive's to 0.20
(Timestral 0.24, Chronos-3 0.08). The typical Hannover drive signal went
from 0.82 to 0.75. So the limit is in the training tables and not in the
model. (As weights the run is useless, as expected of one kind of table:
0.732 on the development set.)

**What was done with it.** 60,000 tables of fast cycles go into the corpus
of the third round, and the generator writes them with every run from now
on. Every check of the third round scores the probe and the Hannover cases.

**The new sources on the ruler of the development set.** The tables of the
four new sources were described with the 56 descriptors and measured
against the NASA cases as the real tables were
(docs/dataset_similarity/ANNEALING_VS_NASA.md; `new_likeness.py` of the
scratch runners). "Kept by the rule" is what the development set's rule
would keep: a table within 105% of the distance from some NASA case to that
case's own table.

| Tables | Number | Median distance to NASA | NASA-like | Beyond NASA | Kept by the rule |
|---|---|---|---|---|---|
| The real tables of the development set's pool | 70,873 | 3.88 | 32% | 11% | 12% |
| The development set | 8,628 | 2.97 | 65% | 2% | all |
| The new sources | 2,576 | 4.17 | 21% | 6% | 31% |
| Hannover, drive signals | 1,275 | 4.33 | 16% | 4% | 17% |
| Hannover, cutting forces | 621 | 4.09 | 14% | 1% | 75% |
| Hannover, one row per run | 29 | 4.15 | 28% | 0% | 10% |
| Transistors | 212 | 4.27 | 32% | 18% | 18% |
| Milling machine | 380 | 3.86 | 32% | 10% | 19% |
| Bearings (Paderborn) | 59 | 2.65 | 83% | 0% | 22% |

As a whole the new sources are a little farther from NASA than the older
real tables. The rule would still keep three in ten, most of them Hannover's
cutting forces: they lie near NASA's composites recordings, the dataset the
older real tables covered worst. The new sources stay out of the
development set and out of training: they are the one yardstick besides
NASA on which no choice was made. Their cases scored on the tables close to
NASA (nMASE, the mean over the four sources; `new_by_likeness.py`):

| Cases of | Cases | Timestral | Chronos-3 | TimeH2O | Basin (best) | Basin, round 2 |
|---|---|---|---|---|---|---|
| NASA-like tables | 531 | 0.834 | 0.845 | 0.859 | 0.856 | 0.864 |
| Tables the rule would keep | 810 | 0.722 | 0.730 | 0.737 | 0.760 | 0.757 |

On the NASA-like tables Basin stands as it does on NASA: behind Timestral
and Chronos-3, level with TimeH2O. Every check of the third round gives
these two rows as well.

## A third pre-training round

**Why.** From round 1 to round 2 the development set gained more than from
all fine-tunes together (version 2: 0.728 to 0.709; long part 0.744 to
0.681), and two thirds of what round 2 gained on its own validation tables
came in the first tenth of the run. The fine-tunes showed which tables the
generator lacked; a short fine-tune can only use them at half strength.

**The corpus.** 1,500,000 tables of the training generator with a new seed
(the seed of round 2 would write its corpus again), and with every run now:
60,000 one-way processes, 60,000 level shifts, 15,000 full-length tables
of one cycle up to 1,832 rows long and 60,000 fast cycles
(`process_curves.write_run_tables`), next to the 23,000 basic shapes round 2
had. Together about 12% of the corpus. The fast cycles were written into
the corpus after its generation had started, by the generator's own code
and seed, so that a new run of the generator gives the same tables. No real
tables: the development set is cut from them. As written on 10 December:
1,874,038 tables (1,500,000 of the generator and 156,038 copies of them,
23,000 basic shapes, 135,000 one-way processes, level shifts and long
cycles, 60,000 fast cycles).

The generation took eleven and a half hours instead of seven. The corpus
went to drive D, which gave every new folder a short name of the old 8.3
kind; from about a million folders in one folder on, finding a free short
name took Windows so long that the generator fell from 63 tables a second
to 2. With short names switched off for the drive
(`fsutil 8dot3name set D: 1`, as administrator) it was back at full speed
at once. Drive E never made short names.

**The run.** `configs/round3.json`: from the weights of round 2, three
epochs, the schedule of round 2 (warm-up to 1e-4, cosine to 1e-5). The run
stops every four hours (`training.max_run_hours`); the averaged weights of
its checkpoint are then written as a model file and scored on development
set version 2 (whole, long part, cases with covariates), the cases from
new sources (with Hannover), the exact-repeat probe and the probe of fast
oscillations, next to round 2 and the best weights. Two checks in a row
clearly behind round 2 end the run.

**The checks.** Lower is better except in the last column (the swing a
forecast keeps of an oscillation of 3.77 rows per turn; 1 is all of it).
"Repeat 600" is the error over naive's on exact programmes that repeat
every 600 rows, from 1,936 rows of history.

| Weights | Updates | Learning rate | Development set v2 | Long part | With covariates | Run-offs | New sources | Hannover drives, median | Repeat 600 | Swing at 3.77 |
|---|---|---|---|---|---|---|---|---|---|---|
| Round 2 | | | 0.7094 | 0.6808 | 0.6815 | 67 | 0.7847 | 0.825 | 0.124 | 0.09 |
| The best weights | | | 0.7078 | 0.6773 | 0.6819 | 37 | 0.7813 | | 0.130 | 0.08 |
| Round 3, check 1 | 93,441 of 716,790 | near its peak, 1e-4 | 0.7179 | 0.6820 | 0.6894 | 48 | 0.7825 | 0.740 | 0.158 | 0.47 |
| Round 3, settled | 20,000 more | 2e-5 falling to 1e-5 | 0.7229 | 0.6906 | 0.6962 | 75 | | | 0.151 | |

Check 1 against round 2: the development set +0.0085 (between +0.0024 and
+0.0152), the long part +0.0012 (between -0.0150 and +0.0185), the new
sources -0.0022 (between -0.0085 and +0.0039) with the median case 0.041
lower. The fast oscillations are being learned. Exact repeats are less
exact than in round 2 at every period from 300 rows. At the highest
learning rate of the schedule a loss on the development set of this size
is what a restart from finished weights gives; it counts as the first of
the two checks of the stopping rule only if the second is behind as well.

**The settling test, and the end of the round.** Whether the loss was the
learning rate was tested directly (`configs/round3_settle.json`): 20,000
more updates on the same corpus from the last weights of check 1, at 2e-5
falling to 1e-5, the end of the schedule. The loss did not come back. The
settled weights are 0.0135 behind round 2 on the development set (between
+0.0072 and +0.0211) and 0.0050 behind check 1 (between +0.0025 and
+0.0087), and the exact repeats are where check 1 had them. The loss sits
in the same sources both times: the hydraulic rig, the pouch cells, the
3W wells and the electricity meters, all sources with repeating
programmes. So it is the corpus and not the learning rate, and the round
was stopped after its first stretch. The weights to use stay the best
weights of trial 9.

Nine tables in ten of this corpus are from the generator of round 2 with a
new seed, so what changed the model is the 12% of new tables (one-way
processes, level shifts, long cycles, fast cycles). Which of the four
costs the copying was not tested. On the same day Chronos-2, fine-tuned
for eight minutes on generator tables, lost on the same kind of source
(docs/MODEL_DESIGN_WEAKNESSES.md, "Tests of 10 December").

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
  without the side effects of a short, strong fine-tune. This is the third
  pre-training round (see its section).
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
- **Version 2 as the yardstick.** The long part shows what the first
  version hid: Basin's distance on long histories, and what a fine-tune does
  to copying from far back. The scripts of the two days scored it from
  stored forecasts; the benchmark stage itself still runs the first version.
- **Cycles longer than 1,000 rows in the corpus.** Trial 12 shows that
  copying from 1,000 to 1,500 points back can be learned (error at 1,500
  points from 0.77 to 0.47 in one short epoch) and what it costs when such
  tables are a fifth of a small set. As a small share of a full round, with
  the tables that do not repeat beside them, it may come without that cost.
- **Exact copying is a matter of the model's design** (the section "Long
  histories"): not of training on exact series, not of 32-bit arithmetic,
  not of a longer context. The two probes (exact programmes by period; the
  read-out of patch values from the stream) take a few minutes and can
  judge a changed design before a long run is spent on it.
