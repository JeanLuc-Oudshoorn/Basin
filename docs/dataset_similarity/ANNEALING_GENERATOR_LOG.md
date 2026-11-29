# Annealing generator log

A second data generator, built on 2026-11-28 and 29 on the branch
`feature/annealing-generator`, for the data Basin is annealed on. The main
generator is broad on purpose; this one is narrow on purpose: its series
should be as hard as possible to tell from the series of the benchmarks
(operational benchmarks, IND-Eval, public datasets).

## What it is

Every table is the record of one small system, drawn as a structural causal
model: a DAG whose nodes are clocks, latent drivers, operating states and
measured channels. Each node has a structural equation from a fixed library
(a clock, a daily shape, a disturbance with memory, a level that steps, a
unit that switches, a sum, a product, a first-order response, a counting
process and so on) and parameters drawn at random. One measured node is the
target, some of the others are the covariates. Which kind of system is
drawn, how many units it has, which influences exist and every parameter are
random; nothing recorded enters a table, and a saved model replays to the
same table.

Code: `src/01_data_generation/annealing_generator.py` (equations, simulation,
the generator class) and `annealing_systems.py` (the kinds of system).

The kinds of system and the ranges of their parameters are tuned so that the
measured channels resemble the benchmark series. That is deliberate
specialisation. **After annealing on this data, Basin's scores on those
benchmarks no longer measure how it does on data it has not been tuned
for.**

## How a trial is judged

1. The generator draws 10,000 tables; the latest 512 points of every target
   are kept.
2. One classifier (LightGBM) is trained to tell these from the real series of
   the three benchmark groups taken together (2,536 operational, 4,960
   IND-Eval, 2,186 public; each group counts a third). It is scored on series
   it was not trained on: five folds, windows of one recording in one fold,
   three divisions averaged. Every real source is seen in training.
   FakeBench-TS is left out: imitating it would take a large share of random
   walks.
3. This is done on the 56 descriptors and on the Chronos-2 embeddings. The
   score is the mean of the two AUCs: 1.0 means always told apart, 0.5 not at
   all. **Lower is better.**

A change is kept when the score falls by more than 0.003 (two samples of one
generator differ by about 0.001), and discarded otherwise. While building one
kind of system, a quicker look is used: a few hundred tables of that system
against the datasets it is the counterpart of, descriptors only.

For reference, under this protocol:

| Generator | Score | Descriptors | Embeddings |
|---|---|---|---|
| Main generator as Basin was trained on | 0.9491 | 0.9660 | 0.9322 |
| Main generator after the changes of `feature/generator-realism` | 0.8819 | 0.9046 | 0.8592 |

## Trials

| # | Change | Score | Descriptors | Embeddings | Operational | IND-Eval | Public | Result |
|---|---|---|---|---|---|---|---|---|
| 0 | First version: 18 kinds of system, shares after the benchmark mix | 0.9275 | 0.9508 | 0.9041 | 0.9448 | 0.9494 | 0.9069 | Starting point |
| 1 | Named knobs with a tuning step, a share of main-generator tables, and an acceptance test (keeps 1 draw in 20) | 0.7300 | 0.6793 | 0.7807 | 0.7602 | 0.7760 | 0.6850 | Kept (-0.1975) |
| 2 | Solar as two systems (hourly, ten-minute); orbit, air temperature and site demand rebuilt | 0.7286 | 0.6797 | 0.7776 | 0.7639 | 0.7823 | 0.6795 | Within noise, carried into 3 (-0.0014) |
| 3 | Refine: ranges, chances and the mix of systems moved towards what the acceptance test keeps | 0.7194 | 0.6686 | 0.7703 | 0.7370 | 0.7750 | 0.6750 | Kept (-0.0106) |
| 4 | Acceptance test also sees a sketch of the series (spectrum, autocorrelation, histograms) | 0.7316 | 0.6958 | 0.7675 | 0.7461 | 0.7883 | 0.6983 | Discarded (+0.0122) |
| 5 | Second acceptance stage on the Chronos-2 embedding and the descriptors (first stage keeps 1 in 8, second 4 in 10) | 0.6662 | 0.6834 | 0.6491 | 0.6871 | 0.7389 | 0.6062 | Kept (-0.0532) |
| 6 | Refine from the candidates both stages keep; solar with smoothly passing cloud, shadows, and the inverter limit before the ripple | 0.6591 | 0.6744 | 0.6438 | 0.6649 | 0.7351 | 0.6102 | Kept (-0.0071) |
| 7 | Another split between the stages (first keeps 1 in 4, second 1 in 5; also 1 in 12.5 and 5 in 8) | 0.6745 | 0.7126 | 0.6364 | 0.6876 | 0.7632 | 0.6115 | Discarded (+0.0154) |
| 8 | Tight groups tuned again with the repaired update; refine with knobs for the main-generator share, which is held at 30% of the draws | 0.6614 | 0.6742 | 0.6487 | 0.6745 | 0.7366 | 0.5997 | No gain, carried into 9 (+0.0023) |
| 9 | Refine by full weights; main-generator share up to 45%; a casting line that holds its settings | 0.6478 | 0.6580 | 0.6377 | 0.6528 | 0.7252 | 0.5959 | Kept (-0.0113) |
| 10 | Refine again; meters, air compressor and grid area tuned against their counterparts | 0.6438 | 0.6528 | 0.6348 | 0.6524 | 0.7216 | 0.5850 | Kept (-0.0040) |

### 0. First version

Eighteen kinds of system, one for each kind of source in the benchmarks: a
casting line, a unit with a steady rhythm, a control rig, a software service,
an oil well, electricity meters, a microgrid, an air compressor, a drilling
rig, a solar site, a tablet press, a water network, a building, a grid
area, a transformer, a weather station, a service that counts events, a pump
test rig. Written from what such systems are, before any tuning. The first
version is told from the benchmark series more surely than the main generator
is: each kind is narrow and not yet where its counterpart is. The main
generator's 0.8819 is the mark to beat.

### 1. Knobs, a broad share and an acceptance test

The first version showed the limit of building systems by hand: each kind is narrow, and a classifier with 56 descriptors tells a narrow kind that is slightly off from its counterpart every time (0.97 to 1.00 per system against its own datasets). Three things were added.

**Named knobs and a tuning step.** Every random choice of a system goes through a named knob (a range or a chance). `annealing_tuning.py` fits those ranges by the cross-entropy method: draw tables, let a classifier say which look most like the system's counterpart, move every range towards the values those tables were drawn at, repeat. The fitted ranges are in `annealing_settings.json`. It helps where the structure of a system is right (the tablet press: 0.970 to 0.957) and not where it is not (the solar site stayed at 1.00).

**A share of tables from the main generator.** One draw in six is a complete table of the main generator (no missing values, no removed rows). It is broad where the systems are narrow.

**An acceptance test.** The generator draws a table and then decides whether to keep it. The decision is rejection sampling with a learned ratio of densities (`annealing_filter.py`): 200,000 candidates were drawn and described; a classifier was trained to tell the benchmark series from them, and its odds say how much more often a series with these descriptors occurs among the benchmark series than among the candidates; the candidates were weighted by those odds and a second classifier trained against the weighted candidates, then a third. A table is kept with a chance proportional to the product of the three odds, so that one candidate in twenty is kept. Per round, the candidates were told from the benchmark series with an AUC of 0.963, then 0.869, then 0.798.

A kept table is a table the generator drew: the simulation of a causal model, with nothing recorded in it. The test decides only which draws are kept. It has seen the descriptors of the benchmark series, not their values, and it can only shift the mix towards what the generator already makes: where no system makes anything like a benchmark series, there is nothing to keep.

What is kept: 40% main-generator tables (one in ten of them passes), 12% casting line, 7% microgrid, 5% metering, and the rest spread over the other systems (one to five in a hundred pass).

The score falls from 0.9275 to 0.7300: on the descriptors, which the test works on, to 0.679; on the embeddings, which it does not see, to 0.781. The benchmark series still recognised as real most surely are solar (0.89) and the UCR series (0.86): the generator makes too little that resembles them.

This trial was scored on the candidates of the pool that the test keeps, weighed by classifiers that did not train on them, and redrawn from their seeds. Drawing through the generator itself gives the same distribution but costs twenty draws per kept table. As a check, 6,000 tables were drawn that way: 0.7368 (descriptors 0.6930, embeddings 0.7806), the same within what a smaller sample and the refitted classifiers explain.

### 2. The systems nothing resembled

After trial 1 the benchmark series recognised most surely were the solar plants (the classifier gave them a 0.89 chance of being real) and the UCR series (0.86): tight groups of near-identical series that nothing in the generator resembled. Their systems were rebuilt from what such plants are.

- **Solar** is now two systems, as the data is two recordings of the same plants: by the hour (ten lit hours a day, three weeks in a window) and every ten minutes (three and a half days). Dull days come in spells; broken cloud is deepest on dull days.
- **Orbit** (the MARS series): the eclipse is short against the time the unit takes to cool, so the dip is a notch and not a floor; the unit warms again fast at first and then slowly, as shell and mass follow at their own speeds.
- **Air temperature**: warmed fast by the sun, cooling slowly all night; how much a day warms follows the weather.
- **Site demand**: a flat night, a quick climb in the morning, a long day with a dip at noon, rest days.

Each was then tuned against its counterpart. The tuning step now picks its elite with a soft classifier (30 small trees): a sharp one tells every table and grades nothing.

Solar fell to 0.84 and UCR to 0.82, but the score moved by 0.0014, which is within what two samples of one generator differ by. On its own this is not a success. It was carried into trial 3, which builds on it, and is kept with that trial.

A trial is from here on scored on the candidates of a fresh pool of 200,000 that the acceptance test keeps (three rounds, 1 in 20).

### 3. Draw what the test keeps

The acceptance test rejects nineteen draws in twenty. What it keeps says what the generator should have drawn in the first place. A new step, `annealing_filter.py refine`, uses that: every candidate of the pool remembers the system it came from and the value every knob was drawn at; every range is moved halfway towards the values of the kept candidates, every chance halfway towards how often they took it, and the mix of systems halfway towards the mix among the kept. 516 ranges and chances moved. The main-generator share went from 19% to 30% of the draws, because its tables pass twice as often as the others.

After a new pool and a new fit the candidates are easier to match (the weights of the pool are worth 580 equal candidates after three rounds, against 89), and the score falls from 0.7300 to 0.7194. Kept, together with the systems of trial 2.

### 4. A wider view for the acceptance test

The acceptance test sees only the 56 descriptors, and the embeddings stayed the easier way to tell the tables (0.77 against 0.67). The test was given a wider view of every series, cheap to compute: the power in bands of the spectrum, the autocorrelation at 21 lags, histograms of the values and of the steps, mean and spread of the window in parts; some ninety numbers beside the 56.

On the same pool: descriptors 0.6686 to 0.6958, embeddings 0.7703 to 0.7675. The test spread its three rounds over more to match and matched the descriptors worse, and the embeddings did not notice. What the embedding classifier uses is not in a spectrum or a histogram. Discarded, and the code removed.

### 5. A second stage that looks at embeddings

If the embeddings are what tells the tables, the acceptance test has to look at embeddings. Embedding every draw would cost twenty model calls per kept table, so the test got a second stage that only the survivors of the first reach:

1. First stage, as before, on the descriptors, but wider: it keeps 1 draw in 8 instead of 1 in 20.
2. Second stage: the Chronos-2 embedding of the outcome's latest 512 points is computed (the model the holdout stage compares Basin with; about 0.1 s per table on a processor), and a chain of three classifiers gives the odds on the embedding and the descriptors side by side. It keeps 4 in 10.

Together 1 draw in 20 is kept, as before. The second stage is fitted on the candidates the first keeps (`annealing_filter.py second`), and like the first it weighs every candidate by classifiers that did not train on it.

Measured on the way:

| Second stage | Score | Descriptors | Embeddings |
|---|---|---|---|
| none (trial 3; first stage 1 in 20) | 0.7194 | 0.6686 | 0.7703 |
| embedding only, 2 rounds | 0.6782 | 0.7052 | 0.6512 |
| embedding and descriptors, 2 rounds | 0.6729 | 0.6815 | 0.6643 |
| embedding and descriptors, 3 rounds | 0.6662 | 0.6834 | 0.6491 |
| embedding and descriptors, 4 rounds | 0.6691 | 0.6845 | 0.6536 |

With the embedding alone the descriptors got worse, because the first stage is now wider; letting the second stage see the descriptors again takes that back. Three rounds are used. Kept: 0.7194 to 0.6662.

What this costs: the generator needs the Chronos-2 model when it draws (on a processor by default; `embedding_stage=False` switches the stage off), and a kept table takes about 1.5 s of one processor core: some 20 draws and two or three embeddings.

**Drawing through the generator.** The scores above are measured on candidates of the pool, each weighed by classifiers that did not train on it. The generator itself was first given one classifier per round, trained on the whole pool. 3,000 tables drawn that way scored 0.6826, against 0.650 for 3,000 of the pool's kept candidates (three parts of 3,000: 0.6507, 0.6486, 0.6511; a smaller sample always scores lower than a larger one, so only equal sizes compare). The two sets could not be told from each other (AUC 0.51), yet one was easier to tell from the benchmarks. The reason: one classifier makes the same mistakes on every table it lets through, and a second classifier can learn them; in the pool, four classifiers each weigh a quarter. The generator now does what the fit does: every round stores its four classifiers, and a table is weighed by one of them, drawn at random. 3,000 tables drawn through the generator then score 0.6646 (descriptors 0.6771, embeddings 0.6520).

### 6. Refine again, and solar a second time

Two things at once, both continuing earlier trials.

**Refine again**, now from the candidates that pass both stages (493 ranges and chances; the main-generator share of the draws goes from 30% to 40%).

**Solar, a second pass.** The ten-minute plants were told mostly by how the output moves from one reading to the next: cloud that changes at every reading leaves a jagged trace, and the real one is smooth with a few sharp edges. Now broken cloud passes smoothly (a first-order response on the disturbance), single clouds cast shadows that fall at once and lift at once, the sun's height drifts slowly with the season, and the inverter limit comes before the small ripple of the output and not after it, so that a clear noon is flat but not a ruler line. Of the ten-minute solar draws, 17% now pass the first stage, more than of any other kind (it was 4%).

Score 0.6662 to 0.6591. Kept.

Found on the way and repaired for the next trials: the step that moves a range towards the elite narrowed every range a little even when the elite was spread like the draws (by 5% per round). Over the seventy rounds of a per-system tuning run that collapses a range to a point, which is what had happened to the orbit, air temperature and site demand systems in trial 2. The update now leaves a range alone unless the elite is narrower than the draws.

### 7. How the two stages share the work

The two stages share the work: the first keeps 1 draw in 8 by the descriptors, the second 4 in 10 of those by embedding and descriptors. On the pool of trial 6 the split was moved both ways, the product staying at 1 in 20:

| First stage keeps | Second stage keeps | Score | Descriptors | Embeddings |
|---|---|---|---|---|
| 1 in 12.5 | 5 in 8 | 0.6734 | 0.6602 | 0.6866 |
| 1 in 8 | 4 in 10 | 0.6591 | 0.6744 | 0.6438 |
| 1 in 4 | 1 in 5 | 0.6745 | 0.7126 | 0.6364 |

A stricter first stage matches the descriptors better and leaves the second too little to choose from; a wider one hands the descriptors to a stage that has 768 other numbers to look at. The split stays as it was. Discarded.

### 8. Tuning that no longer collapses, and a cheaper pool

Three things, after the repair of the range update (see trial 6):

- The orbit, air temperature and site demand systems went back to their default ranges and were tuned again, with the solar systems, each for three minutes against its counterpart. With the repaired update the tuning finds something: ten-minute solar goes from 0.993 to 0.968 against its counterpart (descriptor distance 0.18 to 0.11), the others move less (orbit 1.000 to 0.998, air temperature 1.000 to 0.998, site demand and hourly solar stay near 1.0).
- Refine, for the first time also on the knobs of the main-generator share (which families of unit and pattern, how often a table has one, noise profiles, the share without a trend).
- The main-generator share of the draws is held at 30%: one of its tables takes some twenty times as long to draw as a system's (a pool of 200,000 takes 20 minutes at 30% and 24 at 43%).

Solar is recognised less (the classifier gives a real solar series a 0.72 chance of being real, from 0.84) and so is UCR (0.79 from 0.82). But the score is 0.6614 against 0.6591: no gain. Carried into trial 9, where the 30% limit was given up again.

### 9. What refine aims at, and a steadier casting line

**What refine aims at.** Until now a candidate counted in refine for its chance of being kept, which is at most 1. But a candidate whose weight is far above the cap is not just kept: it stands for tables the generator draws too rarely. Refine now counts every candidate for its full weight in units of the cap (up to 20), across both stages. By that measure the main generator's tables are wanted most: 56% of the weight on 30% of the draws. Its share of the draws was let go to 45% (it settled at 43%).

**The casting line** is the largest benchmark source (a seventh of the weight), and its kept tables were too slow and too smooth: their settings moved every 15 to 400 points, so that a window showed mostly steps and ramps, where the real channels are flows, pressures and levels held at a setting, with noise around it and now and then a move. Settings are now held for up to 6,000 points, the influence of the setting on a sensor can be as small as the noise, and the slow common drift is there in half the tables only.

Score 0.6591 to 0.6478 (descriptors 0.6744 to 0.6580, embeddings 0.6438 to 0.6377). After the first stage the weights of the pool are worth 1,337 equal candidates, against 329 in trial 6: the generator draws more of what the test wants. Kept, with the changes of trial 8.

### 10. A third refine

Refine once more from the pool of trial 9 (395 ranges and chances; the main-generator share reaches its limit of 45% of the draws), and three systems tuned against counterparts that were still recognised: the electricity meters (0.980 to 0.972 against the electricity data, descriptor distance 0.19 to 0.16), the air compressor (0.999, distance 0.25 to 0.20) and the grid area (0.992, distance 0.20 to 0.16).

Score 0.6478 to 0.6438. Kept. The steps are getting smaller: what is left is mostly the tight groups of near-identical benchmark series (UCR, solar, the compressor, electricity), where the generator draws too little that is close enough for the test to keep.
