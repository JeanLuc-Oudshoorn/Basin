# Annealing stage

A short final training phase after the main run, on a small fresh set of
tables in which chosen kinds of series (flat stretches, very smooth signals)
are more common than in the training corpus. Every experiment has its own
folders and never changes the main run's files.

The idea, a proposed first experiment, how to run and judge it, and how it is
implemented are in [docs/annealing/ANNEALING.md](../../docs/annealing/ANNEALING.md).

```powershell
uv run python src/10_annealing/build_annealing_set.py --recipe configs/annealing/flat25.json
uv run python src/03_transforming_input_data/transform.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/04_patch_indexing/index_patches.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/10_annealing/anneal.py --experiment flat25_lr1e-5
uv run python src/06_holdout_test/holdout_test.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/10_annealing/compare_holdout.py --experiment flat25_lr1e-5
```

| File | Purpose |
|---|---|
| `build_annealing_set.py` | draw the set of a recipe and create the experiment folder (CPU) |
| `anneal.py` | train the experiment, starting from the main run's weights (GPU, WSL) |
| `compare_holdout.py` | holdout results before and after, split by kind of point (CPU) |
| `annealing_experiment.py` | recipes, folders, derived configurations |
| `annealing_set.py` | drawing tables from the training generator in a chosen mix |
| `table_categories.py` | the rules that define `flat` and `smooth` |
| `annealing_start.py` | reading the start weights and handing them to the trainer |
| `../01_data_generation/real_data_tables.py` | real recorded series as tables of the generators' form (CPU) |

## Tables that imitate real data

By default a set is drawn from the generator the training corpus was made
with. A recipe can instead take its tables from the second generator
(`src/01_data_generation/annealing_generator.py`), whose tables are built to
be hard to tell from real recorded series:

```json
"set": {"name": "imitation_20k", "tables": 20000, "seed": 3,
        "mix": {"standard": 1.0},
        "generator": "real_data_imitation", "acceptance": "full"}
```

With `"mix": {"standard": 1.0}` every table the generator hands over is
kept. Such tables have no missing values and are 640 to 2,056 rows long.
Everything after the set is as for any other experiment: transform, index
patches, anneal, holdout test. `configs/annealing/real_data_imitation.json`
is a recipe to start from, and `configs/annealing/imitation_smoke.json` a
tiny one that runs the whole chain in a few minutes.

The generator draws a table and keeps it or draws again, by an acceptance
test fitted to real series. `acceptance` chooses how much of that test runs:

| `acceptance` | The test | Draws per kept table | 20,000 tables | Score (10,000 tables) | Needs |
|---|---|---|---|---|---|
| `"full"` (default) | Descriptors, then a Chronos-2 embedding | 21 | about 50 minutes | 0.66 | the Chronos-2 model |
| `"descriptors"` | Descriptors only | 8 | about 17 minutes | 0.73 | nothing else |

Times are for ten worker processes on a six-core machine (`--workers 10`).
The score says how easily a classifier tells the tables from the real
series: 0.5 is not at all, and the training generator scores 0.88 to 0.95.
How it is measured is in
[docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md](../../docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md).

`"full"` computes its embeddings on the processor, with the Chronos-2 model
of the holdout stage (`holdout.chronos` in the configuration). On Windows it
keeps its own copy of the model in `.cache/huggingface_windows`, downloaded
at the first use (the holdout stage's copy is made in WSL and cannot be read
from Windows). `BASIN_ANNEALING_EMBEDDING_MODEL` names another folder with
the model's `config.json` and `model.safetensors`. Ten workers hold about
4 GiB of memory together.

Without `acceptance` in the recipe, `BASIN_ANNEALING_ACCEPTANCE` decides
(`full`, `descriptors`, or `off` for no test at all: every draw is kept, and
the tables are then far easier to tell from real data).

The holdout overlap check is skipped for these sets: the holdout tables come
from the training generator, which this one cannot repeat.

The real series the generator is fitted to are the reference series of stage
13: operational data, IND-Eval and the public datasets. At present these are
also the data Basin is benchmarked on, so after annealing on such a set,
results on those benchmarks no longer measure how the model does on data it
was not tuned for.

## Real recorded series in a set

A set can also hold real data. The real series are first written once as a
collection of tables in the form the generators write (`time_index`,
`outcome`, up to six `covariate_NN` columns, at most 2,056 rows):

```powershell
uv run python src/01_data_generation/real_data_tables.py --name real_v4
```

A recipe then names the collection. All its tables are copied into the set's
folder of generated tables, so transform, patch indexing and training treat
both kinds alike:

```json
"set": {"name": "real_v4_imitation_20k", "tables": 20000, "seed": 3,
        "mix": {"standard": 1.0},
        "generator": "real_data_imitation", "real_data": "real_v4"}
```

`tables` and `mix` are about the generated tables only. With `"tables": 0`
the set holds no tables drawn from a generator.
`configs/annealing/real_data.json` is such a recipe (real tables and basic
shapes, see below), `configs/annealing/real_data_and_imitation.json` one
that also draws imitation tables. In the set's `tables.parquet` real tables have the category
`real_data`.

The collection `real_v4` (26,605 tables, 49.1 million rows, 13 minutes to
make):

| Source | Tables | From |
|---|---|---|
| Mesa del Sol | 5,745 | IND-Eval windows, 10-second data |
| Electricity | 4,055 | IND-Eval windows, 15-minute data |
| 3W | 3,950 | IND-Eval windows |
| NEATS | 2,261 | IND-Eval windows |
| MetroPT-3 | 1,761 | `data/00_public`, the whole recording |
| Hydraulic test rig | 1,693 | `data/00_public`, 17 sensors, the fast ones at ten values a second |
| Tablet compression | 1,383 | IND-Eval windows |
| Solar | 959 | IND-Eval windows, 10-minute data |
| Tennessee Eastman | 1,246 | `data/00_public/TEP_*.RData`, 130 of the 21,000 simulated runs |
| Kelmarsh | 931 | `data/00_public/Kelmarsh_SCADA_*`, 54 sensors of six turbines |
| Industrial boiler | 315 | `data/00_public`, 30 sensors over five days |
| Lithium-ion batteries | 296 | `data/00_public`, 140 cells, one row per charge cycle |
| Battery cycling (NCM+NCA) | 744 | `data/00_public`, nine cells on a 30-second grid, 60 pieces per cell |
| CWRU bearings | 600 | `data/00_public`, two accelerometers at 48 kHz, 60 pieces per recording |
| CNC mill | 160 | `data/00_public`, 18 experiments |
| Triaxial bearing | 136 | `data/00_public`, vibration along three axes |
| Micromill caster | 186 | `benchmarks/micromill-caster` |
| ETT | 68 | `data/00_public`, ETTm1 and ETTm2 |
| BATADAL | 68 | `data/00_public`, without the hours marked as attacks |
| PRONTO | 48 | IND-Eval windows |

How the tables are made:

- **No value twice.** A recording is cut into consecutive pieces of at most
  2,056 rows. IND-Eval's overlapping windows are first put back together
  into the stretch they were cut from; of the files for different forecast
  lengths the one that gives the longest stretch is used. Copies of a
  recording at a coarser step (hourly electricity, ETTh) are left out.
- **One outcome, up to six covariates.** The channels of a piece are dealt
  into tables at random, each channel into one table. ETT names its outcome
  (`OT`). On/off signals and operator settings (MetroPT-3's digital signals,
  BATADAL's pump states, PRONTO's inputs) are covariates only.
- **Left out of a piece:** channels that do not vary, and channels with
  fewer than half of their values as an outcome (a tenth as a covariate).
  Missing values that remain are kept, as in generated tables.

`data/01_real_tables/<name>/tables.parquet` lists for every table the source,
the stretch and rows it was cut from, and the real names of its columns.
`--sources` limits a collection to some sources. A collection is never
overwritten; a changed selection gets a new name, and a set is tied to the
content of the collection it was built from.

Two sources are long recordings of one machine doing the same thing
throughout, and would fill the collection: the CWRU bearing files (2,360
pieces) and the battery cells (some 2,000 pieces on a 30-second grid). Of
each recording 60 pieces are taken, spread evenly over it
(`CWRU_PIECES`, `BATTERY_CYCLING_PIECES`).

Tennessee Eastman is one simulated plant run 21,000 times, which would be
most of the collection. Taken are 25 runs of normal operation from each of
its two such files, and 2 runs of each of the twenty faults from each of the
two files with faults (`TEP_RUNS`). Reading the largest file takes about
4 GB of memory for a moment.

Not in the collection: SKAB (licence). Licences and the credit each source
asks for are in [docs/data_licenses](../../docs/data_licenses/README.md).

## Basic shapes in a set

`"basic_shapes": 2000` in a recipe's set adds that many tables of the
simplest shapes, a third each (`src/01_data_generation/basic_shapes.py`):

| Shape | The outcome |
|---|---|
| `flat` | one value, from the first row to the last |
| `slope` | a straight line from one value to another, up or down |
| `step` | a level line, one instantaneous jump up or down, then a level line at the new value |

The training generator never makes these on their own: it builds every
series from covariates, history and noise, refuses a constant one, and its
jumps usually come in numbers, back and forth. A step here happens once and
the line never returns.

The tables have no noise and no covariates, 112 to 2,056 rows (half of them
2,056, as with the training generator), and levels and changes over several
orders of magnitude. A step lies at least a tenth of the rows from either
end. The shapes depend on `set.seed` alone. In the set's `tables.parquet`
their categories are `basic_flat`, `basic_slope` and `basic_step`.

## Where the tables are

| What | Folder |
|---|---|
| A collection of real tables | `data/01_real_tables/<collection>/tables/` |
| What each real table was cut from | `data/01_real_tables/<collection>/tables.parquet` |
| The tables of a set: generated, real and basic shapes together | `data/04_annealing/<set>/generated/<date>/` |
| Which table of a set is of which kind | `data/04_annealing/<set>/tables.parquet` (column `category`) |
| The set after transform and patch indexing | `data/04_annealing/<set>/processed/`, `.../patch_index/` |

Tables of the imitation generator are drawn straight into the set's folder;
they are kept nowhere else. Real tables are copied there from their
collection.
