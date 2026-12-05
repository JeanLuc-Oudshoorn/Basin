# How Basin is trained

Basin is trained in three rounds. Each round uses less data than the one
before, and that data is closer to real operational data:

| Round | Data | Tables | Epochs | Tokens per parameter | Purpose |
|---|---|---|---|---|---|
| 1. Broad pre-training | Synthetic, from a broad generator | about 11 million | 3 | about 40 | Learn the general shapes and dynamics of operational data |
| 2. Realistic pre-training | Synthetic, from a generator tuned against real data | about 3.7 million | 3 | about 13 | Close the gaps between synthetic and real data |
| 3. Annealing | Real operational data | about 66,000 | 4 | about 0.3 | Final polish on real measurements |
| **Total** | | | | **about 54** (roughly 12 billion tokens) | |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="model_training/figures/training_rounds_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="model_training/figures/training_rounds_light.png">
  <img src="model_training/figures/training_rounds_light.png" alt="Basin's three training rounds and the cumulative tokens per parameter after each epoch">
</picture>

A token is one patch of 16 consecutive values of one series. With 221.5
million parameters, one epoch of round 1 is about 13 tokens per parameter,
so its three epochs come to about 40. The figures for rounds 2 and 3 are
extrapolated from round 1 by their number of tables and epochs, assuming
their tables are about as long and have as many series as round 1's; they
were not counted.

## Round 1: broad pre-training on synthetic data

Foundation models need a massive amount of pre-training data. Basin's base
comes from about 11 million synthetic tables, trained for three epochs.

Every table is drawn from a broad generator built for high coverage. Each
table is a *structural causal model* (SCM): a causal graph (a DAG) of hidden
drivers, sensors and outcomes, together with the equations that link them.
On top of that the generator adds trends, seasonality, control loops,
process episodes, equipment behaviour, sensor artefacts and missing data.
The tables are broadly designed to resemble the many kinds of operational
data, but at this stage that resemblance is not checked at a granular
level. The aim is breadth: as many different systems and behaviours as
possible.

See the [technical overview](TECHNICAL_OVERVIEW.md#generate-synthetic-operational-data)
for how the generator works.

## Round 2: pre-training on a generator tuned against real data

The second round uses about 3.7 million new tables from a more specialised
version of the same generator, again for three epochs.

To build that version, we first collected a wide variety of real operational
datasets. We then used them to find where the generator falls short:

1. **Train a classifier.** A LightGBM classifier learns to tell real tables
   from synthetic ones, using features that describe each series' shape,
   dynamics and statistics.
2. **Find the giveaways.** For new tables, the classifier predicts whether
   each one is real or synthetic. When it is very confident, that is a
   giveaway: the table shows something that the other kind of data lacks.
3. **Reverse engineer the gap.** The features of those tables show what the
   generator is missing, for example a kind of recording, a control pattern
   or a cycle.
4. **Add it to the generator,** and check that the classifier finds real and
   synthetic tables harder to tell apart than before.

We repeated this loop over several rounds of changes, then drew another 3.7
million tables from the improved generator for this round of training. The
generator still builds every table from scratch as an SCM; it does not copy
real tables.

The change logs and measurements are in
[`dataset_similarity/`](dataset_similarity/), starting with the
[generator change log](dataset_similarity/GENERATOR_CHANGELOG.md).

## Round 3: annealing on real data

The final round is a short *annealing* stage: four epochs on about 66,000
tables of real data from roughly 35 real-world operational processes, such as
compressors, turbines, batteries, bearings, machining and process plants. The
learning rate decays towards zero over this stage.

Annealing matters because, especially for smaller models, a final stage on
high-quality data can improve model quality considerably. Language-model
training shows the same effect: the Llama 3 report found that annealing on
high-quality data clearly improved its 8B model, while the gains for its
405B model were negligible ([Llama 3 report](https://arxiv.org/abs/2407.21783),
see also [MiniCPM](https://arxiv.org/abs/2404.06395)).

Every real dataset was checked for its licence before use. The sources and
their credit lines are listed on the
[attribution page](data_licenses/ATTRIBUTIONS.md), and the licence review is
in [`data_licenses/README.md`](data_licenses/README.md). How the annealing
stage works is described in [annealing](annealing/ANNEALING.md).

**Transparency.** Basin is built to be as transparent as possible. The
[attribution page](data_licenses/ATTRIBUTIONS.md) points to the exact datasets Basin is trained on, not just to the
general repositories they come from, and the full code for data generation
and training is available in this repository.

## Why not train on real data only?

If real data is so valuable, why is most of Basin's training data synthetic?
There are three reasons.

1. **There is not much real operational data.** Plenty of economic and
   financial time series are available online, but operational data is
   scarce. Even many of the operational datasets you do find online are
   simulated or synthetic themselves.
2. **Every dataset needs a licence check.** For each real dataset we have to
   inspect the licence to find out whether we may train on it at all. That
   takes time and rules out a good share of what is available.
3. **One dataset is one process.** Even a large real dataset measures a
   single process, for example the compressor of one train or the turbines
   of one wind farm. A pre-trained foundation model needs data on many, many
   different processes. A generator can build a new system for every table.

So the synthetic rounds give Basin breadth, and the real data in the final
round anchors it in real measurements.
