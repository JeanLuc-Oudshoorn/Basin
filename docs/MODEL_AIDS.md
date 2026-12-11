# Aids built into the small Basin

Written on 11 December 2026. The numbers are from the trials at small size
(about 31 million parameters) recorded in `MODEL_DESIGN_WEAKNESSES.md`.
"Error" is always the error of the forecast divided by the error of
repeating the last value, so lower is better and 1.0 is no better than the
last value.

## What an aid is

An aid is a small part inside the model that does one job by a rule we
wrote, where the network on its own does that job badly. It has two halves:

1. **A rule written by hand.** It computes one or more candidate forecasts
   straight from the history, by arithmetic. Nothing in this half has to be
   learned to make it work.
2. **A small learned network that decides how far to trust the rule.** It
   sees the candidates, a few numbers that say how reliable they look, and
   what the main network would forecast on its own. It answers, per forecast
   step: move this far towards the candidate.

So an aid is part of the model, not a correction afterwards. It is trained
together with the rest from the first update, it runs inside the one pass
that makes a forecast, and the main network learns to rely on it. At the
start of training the trust is set close to zero, so the model begins as
the plain model and opens the aid only where that lowers the error.

Why this suits Basin: its network reads the history in one sweep and keeps
a running summary. A summary is good for "what kind of series is this" and
poor for "what were the exact values 600 steps ago". An aid hands the exact
values over directly.

The published models use tricks of the same standing (the average with the
forecast of the mirrored series, reading a short history four times at a
finer grain). The rule agreed for Basin: an aid is fair as long as the
model does not become much larger than the models it is compared with, and
a forecast does not become dramatically slower.

| | Parameters | Added time per training update | Time per forecast |
|---|---|---|---|
| Small Basin without aids | 30.9 million | | 3.0 to 3.5 ms |
| + look-up of the history | + 0.23 million | + about a fifth | 4.5 to 5.2 ms |
| + first-steps rule | + 0.02 million | + 18% | to be measured |
| Timestral-28M | 28 million | | 28 to 32 ms |
| Chronos-3 tiny | about 25 million | | 23 to 24 ms |

Time per forecast: one request at a time on this computer's GPU, histories
of 256 and 1,024 points, the median of 120 requests, each model as its
package runs it by default (the published models with their mirror pass,
Basin with its compiled kernels). Basin with the look-up is about five
times faster per forecast than the two published models, so there is room
for a second pass.

## Aid 1: the look-up of the history

**The weakness.** When a machine runs the same programme again, the best
forecast is what happened the last time. The published models copy such a
repeat almost exactly. The small Basin without the aid hardly copied at
all: error 0.24 for a cycle of 150 steps and 0.63 for a cycle of 600, where
the published small models stand at 0.04 and 0.08 to 0.12.

**How it works**, for one forecast:

1. *Take the present situation.* The last 1,024 steps of the history are
   the "query". To keep it small they are described by 160 numbers: the
   last 64 steps one by one, the 192 steps before them as 48 means of 4
   steps, and the 768 steps before those as 48 means of 16 steps. Recent
   history is seen sharply, older history in outline.
2. *Compare it with every earlier moment.* For every earlier step in the
   history, the same 160 numbers are taken for the stretch that ended
   there, and the two are compared. Three things count: how alike the
   shapes are, how far apart the two levels are, and a small penalty for
   history that the earlier moment does not have (near the start of the
   series there is not enough behind it to compare).
3. *Read what came next.* For the moments that match best, the model reads
   the steps that followed them, 112 steps ahead. This is done three ways:
   the single best match, a few best matches averaged, and many loosely
   similar moments averaged. Each is offered twice: as it was, and moved to
   the present level. That gives six candidate forecasts.
4. *Decide how far to trust them.* A small network sees the six candidates,
   how close the matches were, how many good matches there were, how far
   back they lie, how much the matches disagree, and what the main network
   forecasts on its own. Per step it sets how far the forecast moves towards
   each candidate and how much the uncertainty band narrows.

**What is written by hand and what is learned.** Steps 1 to 3 are
arithmetic. Only 164 numbers in them are learned: how much each of the 160
parts of the query counts, how much the level counts, and the size of the
penalty. The network of step 4 is learned (0.23 million parameters).
Training changed the 164 numbers a good deal: the weight on the last 64
steps went from 16% to 59%, and the weight of the level fell by a factor
of ten. Real series want the recent shape matched closely and care little
whether the level agrees.

**What it brought** (same training length, 89,600 updates):

| | Development set | Long histories | New sources | Cycle of 150 | 300 | 450 | 600 |
|---|---|---|---|---|---|---|---|
| Without the look-up | 0.7434 | 0.7402 | 0.8253 | 0.237 | 0.377 | 0.601 | 0.632 |
| With the look-up | 0.7282 | 0.6927 | 0.7891 | 0.025 | 0.076 | 0.117 | 0.116 |
| Chronos-3 tiny | 0.7191 | 0.6697 | 0.7710 | 0.035 | 0.039 | 0.099 | 0.076 |
| Timestral-28M | 0.7170 | 0.6865 | 0.7672 | 0.042 | 0.049 | 0.067 | 0.115 |

The distance to the two published models is less than half of what it was.
It is not closed.

**Why long cycles are still behind.** For cycles of 750 to 1,200 steps the
model scores 0.20 to 0.64, the published small models 0.09 to 0.61. Two
causes are possible: the rule does not find the right place, or the rule
finds it and the trust network does not believe it. This was tested by
taking the best match alone as the forecast, with no trust network
(`rule_drift_lab.py`, 1,936 points of history):

| Cycle length | 750 | 900 | 1,050 | 1,200 |
|---|---|---|---|---|
| Best match alone, rule as set by hand | 0.040 | 0.047 | 0.074 | 0.057 |
| Best match alone, rule as trained | 0.040 | 0.051 | 0.071 | 0.056 |
| The trained model (rule and trust network) | 0.195 | 0.349 | 0.500 | 0.644 |
| Chronos-3 tiny | 0.085 | 0.140 | 0.408 | 0.202 |
| Timestral-28M | 0.116 | 0.126 | 0.506 | 0.613 |

- **The rule finds the right place**, as exactly as copying one cycle back
  by hand, and more exactly than both published models copy. Training did
  not damage it.
- **The trust network does not believe it.** With a cycle of 1,000 steps
  in a history of about 2,000 there is one earlier occurrence, far back,
  with little history behind it to compare. Few training tables repeat
  over such lengths (15,000 long-cycle tables in 1.87 million, under 1%,
  and about one standard table in twenty), so in training a single far
  match of that kind was usually a coincidence and the network learned
  caution. This reading fits the numbers but is not proven; the test is to
  train with more such tables.
- **So the next step is training data, not a change to the mechanism.**
- **On real cases this caution costs little.** A test on 5,436 real
  development cases showed that where copying is clearly right, the
  trained model already forecasts about as well as the copy. The large
  loss shows on made-up exact repeats, not in the development set, so
  fixing it is worth a few thousandths there at most.

**Would a longer history help?** For the series themselves, yes: with
4,096 points a cycle of 1,000 shows four times, and trusting it is easy.
For the goal, no, for two reasons. First, in this test the published models
were given the same 1,936 points and still trust the single earlier
occurrence more, so the length is not what holds Basin back. Second, no
case in the NASA benchmark or the development set has more than 2,048
points of history, so a longer limit cannot change either score. What
should help is teaching the trust network: more training tables in which a
long, irregular stretch comes again (see the section on training data).

## Aid 2: the first steps

**The weakness.** The small Basin trails most at the very start of the
forecast. Error at forecast step 1, in units of a typical step of the
history: 0.53 with the look-up, against 0.47 for Chronos-3 tiny and 0.41
for Timestral-28M (13% and 28% behind). At steps 65 to 112 the distance is
4 to 5%. In 44% of the cases simply repeating the last value beats Basin
at step 1.

The first steps of a forecast depend on fine detail: the exact last value,
the direction of the last few steps, a fast ripple. That detail is what a
running summary keeps least well.

**How it works**, for one forecast:

1. *Fit a simple rule on this series alone.* From the history the aid
   works out the best recipe of the form "the next change is a weighted sum
   of the last 32 changes, plus a constant". This is classical statistics
   (an autoregression), solved exactly by arithmetic inside the model. No
   training is involved and the recipe is new for every series.
2. *Roll it forward.* The recipe forecasts step 1, feeds that back in,
   forecasts step 2, and so on for 32 steps. That is the first candidate.
3. *Add the plainest candidate.* The last value, repeated. That is the
   second candidate.
4. *Decide how far to trust them.* The same trust network as in aid 1 now
   also sees these two candidates, plus how much of the past the recipe
   explained and how much history it was fitted on. Per step it sets how
   far the forecast moves towards each. Both candidates are offered for
   the first 32 steps only; they say nothing useful further out.

**Evidence so far.** Tested outside the model first, with nothing trained:
the recipe alone has an error of 0.50 at step 1, better than the small
Basin (0.62 at the time of the test) and close to Chronos-3 tiny (0.47).
It beats Basin at step 1 in 56% of the cases. It decays fast: at step 8 it
is worse than Basin. The best fixed mix of the two gave 0.49 at step 1.
A learned trust per case should do better than a fixed mix.

**What to expect.** A gain at steps 1 to 8, little beyond. The first 8
steps are 7% of the forecast, so the gain on the headline score will be
small, a few thousandths. It matters more if the model is used for short
horizons.

**Status.** Shown to work inside the model (screen of 20,000 updates, 11
December): the error at step 1 fell from 0.618 to 0.458, level with
Chronos-3 tiny (0.467); steps 17 and beyond did not change, and the
headline scores moved by 0.001 to 0.006 in both directions. A second
version is queued: a lab test showed that on histories under 256 points
(a third of the cases) a rule on the last 8 changes beats the rule on 32
(0.500 against 0.598 at step 1), so the trust network gets both.
Exponential smoothing was tested as well: with a damped trend it equals
the rule at step 1 and is worse after it, so it is kept in reserve.

## Other weaknesses, and what an aid could do about each

After the look-up, what is left is not concentrated anywhere. The model is
a little behind at every forecast step and on most sources, and it picks
the size and direction of the coming movement slightly less well
(correlation with the truth 0.39 against 0.42 to 0.43). That is the
pattern of a model that has seen less, or less suitable, training data,
not of a missing mechanism. So the list of aids with a good chance is
short.

| Weakness | Possible aid | Evidence | What I expect |
|---|---|---|---|
| A long cycle is found and not trusted | Let the look-up check itself: ask "would copying have forecast the last 112 steps of the history correctly?" and give the answer to the trust network | Tested without training on 5,436 real cases: the check does say when the copy is good, but there the trained model is already about as good as the copy | At most 0.002 on the development set and 0.004 to 0.006 on long histories. A small item |
| The same | Train the trust network on more examples: run the look-up on half the forecast origins in training instead of a quarter | The trust network is the weak half and sees a quarter of the examples | Modest gain, at the price of more training time |
| First steps | Aid 2 | Above | Small gain on the score, clear gain at steps 1 to 4 |
| Forecast noise | Average with the forecast of the mirrored series, as both published models do | Measured on the small model: 0.7282 to 0.7270 on the development set, 0.6927 to 0.6897 on long histories; costs a second pass, which the time budget allows | Small and certain. To be switched on in the final model |
| Uncertainty bands | Width of the band from how well the two rules fitted the history | The quantile score is 2% behind Timestral-28M where the point score is 1.6% behind, so the bands are slightly worse than the middle | Small. Not started |

Checked and dropped, so that they are not tried again:

| Idea | Why it was dropped |
|---|---|
| An aid that continues trends | Measured on all 8,067 cases: Basin follows ramps as far as the published models do, and adding a straight line makes every model worse |
| A second, fixed matching rule for long cycles | The trained rule finds long cycles as well as the hand-set one (table above) |
| Correcting the forecast by the error on the end of the history | Tried on the large Basin on 9 December: no gain |
| Better use of the other variables of a table | Measured on 9 December: the published models gain as little from them as Basin does |
| A longer history than 2,048 points | No benchmark case is longer |

## What aids cannot fix: the training data

**What the small models are trained on.** Only generated tables, the corpus
made on 9 December for the third round: 1.87 million tables.

| Kind of table | Tables | Share |
|---|---|---|
| Main generator (systems of cause and effect with operational patterns) | 1,500,000 | 80% |
| Copies of those: sign flipped, coarser sampling, block means, minima, maxima | 156,000 | 8% |
| One-way processes (wear, charge, settling curves) | 60,000 | 3% |
| Level shifts | 60,000 | 3% |
| Fast cycles | 60,000 | 3% |
| Basic shapes (plain cycles, steps, slopes, flat lines) | 23,000 | 1% |
| Long cycles (period up to 1,832 steps) | 15,000 | 0.8% |

- Half the tables have 1,969 rows or more, none more than 2,056; one in
  six has fewer than 624.
- A run of 89,600 updates passes over the corpus about twice and sees
  about 3.9 million table windows (an update holds 43 tables on average,
  not the 64 an earlier version of this text assumed). Published small
  models report 26 to 128 million. No real table is used.

**What earlier tests say about this data.**

- Tables in which an irregular stretch longer than the forecast comes
  again ("repeating programmes") were the one kind that improved a
  published model on real cases in a short fine-tune (long histories
  -0.050, new sources -0.022). The corpus above has few tables that
  repeat: 20,000 plain cycles and 15,000 long cycles, under 2% together.
  Standard tables without them made the copying of programmes worse.
- No other kind could be told from another on the development set as a
  whole.
- Real tables improve the sources they come from and hardly carry over to
  other sources, for Basin and for a published model alike.

**How the data will be judged before any long run.** One change to the
corpus at a time, on the small model with the look-up, 20,000 updates
(about 70 minutes), read on the development set, its long part, the new
sources, the sources with repeating programmes and the exact repeats. The
run-to-run noise of such a screen has not been measured yet; a repeat of
the control with another seed comes first, so that a difference can be
told from chance.

First candidates, in order of evidence:

1. Raise the share of repeating tables from 2% to about 9%. First by
   counting the present ones five times, which needs no new data. If that
   helps, by generating new ones with repeats that are not exact.
2. Run the look-up on more forecast origins in training.
3. Leave out one kind at a time (the copies first: 8% of the corpus) to
   find what is waste.
4. More tables of the main generator in place of second passes over the
   same ones, to see whether fresh tables are worth more than repeats.

**A constraint for a run of several days.** Three days of training is
about 60 million table windows, 32 passes over the present corpus. A
corpus large enough to keep it to three passes would be about 20 million
tables: a week of generation on this computer and 0.5 TB of disk. So what repetition costs (candidate 4) has to be known before
such a run is planned.

## The yardsticks

- **Development set, version 2: 8,067 cases**, all real tables, none used
  in training. 7,194 are the tables that match a NASA case most closely on
  56 descriptors (each NASA case keeps its nearest table and all within
  105% of that distance), cut to the history length of the NASA case they
  match. 873 are long cases (1,936 or 2,048 points) chosen the same way
  for the NASA cases with 2,048 points. 54 sources.
- **New sources: 2,534 cases** from four sources that no Basin has trained
  on.
- **Exact repeats**: made-up series that repeat exactly, cycles of 150 to
  1,800 steps.
- The NASA benchmark itself is not used for any choice. The small
  published models have not been run on it yet, so their NASA marks are
  not known.
