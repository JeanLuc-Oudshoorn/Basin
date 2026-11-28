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
