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
