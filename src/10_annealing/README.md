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

## Tables that imitate the benchmark data

By default a set is drawn from the generator the training corpus was made
with. A recipe can instead take its tables from the second generator
(`src/01_data_generation/annealing_generator.py`), whose tables are built to
be hard to tell from the benchmark series:

```json
"set": {"name": "benchmark_like_20k", "tables": 20000, "seed": 3,
        "mix": {"standard": 1.0}, "generator": "benchmark_like"}
```

With `"mix": {"standard": 1.0}` every drawn table is kept. Such tables have no
missing values and are 640 to 2,056 rows long. How that generator is built
and tuned is in
[docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md](../../docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md).

Such a set takes longer to draw than one from the training generator. The
generator keeps about one table in twenty that it draws, and for the tables
that pass its first check it computes a Chronos-2 embedding. On a six-core
machine with ten workers 3,000 tables took 23 minutes; 20,000 take about two
and a half hours. It needs:

- the Chronos-2 model of the holdout stage (`holdout.chronos` in the
  configuration), or a folder with the model named by
  `BASIN_ANNEALING_EMBEDDING_MODEL`;
- nothing else by default: the embeddings are computed on a processor.
  `BASIN_ANNEALING_EMBEDDING_DEVICE=cuda` computes them on the graphics card,
  once per worker process; do not set it while a training run uses the card.

`BASIN_ANNEALING_ACCEPTANCE=off` draws without the check: every table the
generator draws is kept. That is twenty times as fast, and the tables are
then much easier to tell from the benchmark data.
After annealing on it, results on the benchmarks it imitates no longer
measure how the model does on data it was not tuned for.
