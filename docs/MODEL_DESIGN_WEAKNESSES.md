# Basin 220M: weaknesses of the design, for a next model

Written 10 December 2026, from the measurements of 8 to 10 December
([the improvement record](annealing/IMPROVEMENT_LOG_2026-12-09.md); section
names below refer to it). It is meant for the day a new model is designed
from scratch: what in the present design holds Basin back, how sure that is,
and how a new design can be judged before a long training run is spent on it.

The model it describes
([design write-up](model_training/HYBRID_220M_2026-11-15.md)): the history
of the target and its covariates, at most 2,048 points, is standardised per
variable with the mean and spread of everything before each point and passed
through asinh; cut into patches of 16 points; run through 24 RWKV-7 blocks
of width 768, with an attention layer over earlier patches and an attention
layer across variables after every fourth block; and the stream at the last
patch is turned by one head into 112 steps of 9 quantiles.

Each point is graded:

- **Measured**: a test isolated it; training tables did not change it.
- **Likely**: the measurements point to it; it was not isolated.
- **Open**: suspected, no test yet.

## Summary

| # | Weakness | Grade | Where it costs |
|---|---|---|---|
| 1 | A repeat in the history is copied three to four times less exactly than by the other models | Measured | the cases that are easy to forecast, which hold all of the remaining distance on the development set |
| 2 | Standardising with the running mean and spread hides level and slope | Likely | ramps, steps, curves that settle; forecasts that run off |
| 3 | No lower limit on the spread; sinh on the way back | Measured | a few forecasts that run off; needs guardrails after the model |
| 4 | Histories of at most 2,048 points; little gain beyond 1,024 | Measured (the limit), Likely (the cause) | long recordings |
| 5 | One vector at the last patch has to carry all 112 steps | Open | may be part of 1 |
| 6 | Covariates: used a little less than by Chronos-3 | Open | small on the data at hand |
| 7 | Weights are chosen on the median forecast only | Open | the quantiles (nCRPS) |

What is **not** a weakness of the design, although it looked like one:

- Oscillations faster than four rows per turn: learned in fourteen minutes
  once the training tables had them (trial 18).
- Copying from more than 1,000 points back: learned from tables with such
  cycles (trial 12).
- The 16-bit arithmetic of the blocks: the same forecasts in 32 and 64 bits.
- A period that does not fit the 16-point patches: copied as exactly as one
  that does.
- The last patches of a full history, of which training never asks a full
  forecast: no loss measured.

## 1. Inexact copying (Measured)

On made-up series that repeat a programme of levels and ramps exactly, Basin
has 0.09 to 0.12 of naive's error at periods of 150 to 900 points; Timestral,
Chronos-3 and TimeH2O have 0.02 to 0.06 ("How far back a model copies"). The
error is the same at the first forecast points as at the last, on level
stretches as at jumps.

It is not a matter of training: one epoch on 30,000 exact programmes without
any noise moved it from 0.089 to 0.084 (trial 13). Nor of arithmetic or of
patch borders (above).

What was seen inside the model ("Inside the model"):

- The values of a patch can be read back from the stream with an error of
  0.002 after the embedding, 0.038 after block 12 and 0.121 after block 24.
  A typical step inside a patch is 0.072. The stream forgets what exactly
  stood in a patch as it goes up.
- The attention heads that find "one period back" sit after blocks 12, 16
  and 20. They look up the right place, in a stream that by then holds an
  inexact picture of it.
- Without the six attention layers over earlier patches there is no copying
  at all: the recurrent blocks do not do it.

One remedy was tried and failed (trials 14a and 14b): a second path that
hands every attention layer the patch as it entered the model. The path was
in use after the fine-tune and the copying no more exact. So exactness is
also lost between the look-up and the forecast (see 5), or the look-up is
not sharp enough. A short fine-tune of a changed model may also not be a
fair test of a design.

Why it matters: on the development set Basin is ahead of the mean of the
other three wherever they do worse than naive, and trails only in the 1,211
cases they forecast with under a quarter of naive's error; there its error
is 1.4 to 1.6 times theirs ("What was learned", point 7). In the 50 easiest
cases of the long part it is three times theirs.

For a next design: keep the patch's values reachable from the layers that
do the look-up and from the head (skip paths from the embedding that are
there from the first update on, not added afterwards), or let the forecast
be built from several positions (see 5).

## 2. The running mean and spread (Likely)

Each point is standardised with the mean and spread of all points before it.
In that view a straight ramp looks like a level line, and a level stretch
after a step looks like a slow fall back to the old level; the model is told
neither the mean nor the spread ("What was learned", point 2). Basin needed
thousands of tables of one-way processes and level shifts to stop going back
to an earlier level, and about 30 forecasts of the development set still run
off that way.

It cannot be changed at forecasting time alone: the model was trained on
that view. A next model could be given a view that keeps level and slope:
standardise with a fixed stretch (the whole history, or its last part) and
tell the model the numbers; or add the first differences as a second input.
This is a change to the pipeline more than to the network and needs a
training run to judge.

## 3. No lower limit on the spread (Measured)

A history that stays level for long has a spread near zero; the model's
output is multiplied by it after sinh, and small errors in model units
become forecasts many times naive's error. Round 2 without guardrails had 84
forecasts with more than ten times naive's error on the NASA benchmark. The
guardrails after the model remove most of them, and cost one NASA group
(`igbt_aging`). A next model should have the limit inside (a floor on the
spread, present in training), so that no rule after the model is needed.

## 4. Histories of at most 2,048 points (Measured limit, Likely cause)

Basin reads 128 patches; Chronos-2 reads 8,192 points, TimeH2O 16,384,
Timestral and Chronos-3 32,768. The NASA benchmark has no history over
2,048 points, so the limit itself costs nothing there. Within its limit
Basin gains least from more history: error from 1,936 points over error
from 1,024 is 0.965, the others' 0.93 to 0.95 ("The same cases from shorter
and longer histories"). Over half of its distance at 1,936 points is in
cases where the longer history cuts the others' error by a fifth or more,
which is mostly point 1 again.

## 5. One vector for 112 steps (Open)

The forecast is read from the stream at the last patch alone: 768 numbers
become 7 patches of 16 steps in 9 quantiles. To continue a repeat exactly,
that one vector must hold seven patches looked up at seven places in the
history. Trials 14a and 14b suggest that exactness is lost after the
look-up as well. Not tested. A design in which each future patch has a
position of its own that looks into the history would not have this
bottleneck; the HART paper (`docs/HART_hybrid_rkwv_transformer_tsfm.pdf`)
reports that such positions need attention next to the recurrent blocks,
or the history fades across them.

## 6. Covariates (Open)

What was measured, on the 6,793 development cases with covariates, each
model run with and without them ("Cases with and without covariates"):

| Model | With covariates | Without | Better with them in |
|---|---|---|---|
| Basin (best weights) | 0.672 | 0.678 | 50% of cases |
| Timestral | 0.670 | 0.673 | 54% |
| Chronos-3 | 0.664 | 0.679 | 56% |

Basin uses covariates about as much as Timestral and less than Chronos-3.
Nobody gains much on these data.

Basin is behind on the cases with covariates and ahead on those without.
That is not the covariates: with covariates taken away from every model,
Basin's typical case is still 2% behind on the same cases. It is the kind of
series (sources that record several signals at once).

On FakeBench-TS, made-up covariates that carry no information move Basin's
forecast least of all models. That is the right behaviour there. It does
not show whether Basin takes enough from covariates that do carry
information, and no test here separates the design (attention across
variables after every fourth block only) from the training data (how the
generator ties covariates to the outcome). Training gives no error signal
for the covariates themselves; forecasting them as a side task was proposed
in the reviews and never built.

## 7. Weights chosen on the median forecast (Open)

A run keeps the weights with the best table MASE (median, 10th and 90th
percentile). The quantiles do not count. On NASA Basin's nCRPS is 0.552
against 0.527 for Timestral and Chronos-3. A next training recipe could let
the quantile loss have a say in which weights are kept.

## How much of the distance is design

An estimate, not a measurement.

From round 1 to the best weights of today, everything gained came from
training tables, more training and the guardrails, with the design
unchanged: on the development set from 0.728 to 0.708, on its long part from
0.744 to 0.677, on NASA from 0.781 to 0.767. Most of the weakness seen in
November was therefore data and procedure.

Of what is left (NASA: 0.767 against 0.737; long part: 0.677 against 0.647
to 0.653), one part is known to be data (fast oscillations, now in the
corpus of the third round) and one part is known not to be (point 1, in
exactly the cases that hold the remaining distance on the development set).
Roughly half each is a fair guess. A third thing cannot be separated from
either here: the other models were trained on real recordings of very many
sources, Basin on made-up tables only.

## Judging a new design before a long run

Three probes take minutes on a GPU and need no benchmark:

- **Exact repeats by period**: programmes of levels and ramps repeated
  exactly, periods 150 to 1,800 points; error over naive's. The other
  models' level is 0.02 to 0.06 up to 900 points.
- **Read-out of a patch from the stream**: a linear read-out of a patch's
  own values after each block. Today 0.002 at the bottom, 0.121 at the top.
- **Fast oscillations**: 960 sines of 2.3 to 24.6 rows per turn; how much
  of the swing the forecast keeps in its second half.

The scripts are in the working folder of the session of 8 to 10 December
(`repeat_score.py`, `fast_prepare.py`, `fast_score.py`, `long_run.py`) and
are not yet in the repository.
