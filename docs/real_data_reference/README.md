# Real-world reference data

Real recorded data that Basin's development now uses, and the results of the
models on it.

| Document | Data | Stage |
|---|---|---|
| [OPERATIONAL_DATA.md](OPERATIONAL_DATA.md) | Four public datasets of operational data: an aluminium caster, a simulated industrial system (CATS), cloud service telemetry, and the operational series of the UCR anomaly archive | `src/11_operational_reference` |
| [IND_EVAL.md](IND_EVAL.md) | [IND-Eval](https://huggingface.co/datasets/cognitedata/IND-Eval): industrial series from eight sources | `src/12_ind_eval_reference` |

## Why this is not under benchmark results

Until 2026-11-29 both were benchmarks: data Basin had never seen, used only
to measure it. Since then they are used to make Basin better:

- The generator that imitates real data
  (`src/01_data_generation/annealing_generator.py`) is fitted so that its
  tables are hard to tell from these series, together with the public
  datasets in `data/00_public`. Basin is annealed on those tables.
- The data may also be used for training directly.

A model that has been tuned to data cannot be tested on it. So:

- **The two reports are baselines.** They hold the results of Basin's weights
  after epoch 3, measured before any of this. For that model they are still
  a fair test, and they are the numbers a later model is compared with.
- **Results of later models on this data show fit, not generalisation.** If
  an annealed model does better here, that is what annealing was meant to
  do; it does not show that the model does better on other real data.
- **Benchmarks are elsewhere.** The holdout set and FakeBench-TS are in
  [docs/benchmark_results](../benchmark_results/README.md). A new benchmark
  on real data that has no part in training or in fitting the generator is
  being built as stage 14.

Stages 11 and 12 still run and score the models on this data. How the
imitating generator uses it is in
[docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md](../dataset_similarity/ANNEALING_GENERATOR_LOG.md).
