# Benchmark results

Results of Basin against published time-series foundation models. All
results below are of Basin's best weights after epoch 3 (221.5 million
parameters).

## Overall

| Benchmark | What it measures | Basin | Timestral | TimeH2O-v1 | Chronos-2 |
|---|---|---|---|---|---|
| [Holdout set](HOLDOUT_SET.md) | Median MASE over 49,475 tables (lower is better) | **4.31** | 4.67 | 4.76 | 5.06 |
| [FakeBench-TS](FAKEBENCH_TS.md) | RMSE against the best possible forecast of 50,000 random walks (1.000 is the best a forecast can expect) | 1.079 | **1.047** | 1.115 | 1.058 |
| [NASA prognostics data](NASA_PROGNOSTICS.md) | Error of the median forecast on twelve real datasets, over that of the naive forecast (below 1 is better than naive) | 0.791 | **0.744** | 0.777 | 0.826 |
| [NASA prognostics data](NASA_PROGNOSTICS.md) | Error of the quantiles (CRPS) on the same data, over that of the naive forecast | 0.691 | **0.510** | 0.532 | 0.563 |
| [Holdout set](HOLDOUT_SET.md) | Median time of one forecast on an RTX 5070 | **6.1 ms** | 47.7 ms | 144.4 ms | 17.1 ms |

- **Holdout set.** Basin is the most accurate model, and its lead grows with
  the difficulty of the table. The holdout tables come from the same
  generator as Basin's training data, which favours Basin.
- **FakeBench-TS.** On series that cannot be forecast, all four models stay
  within 5% to 12% of the best possible score. Basin is third in accuracy,
  second in the quality of its uncertainty bands, and with Timestral the
  least disturbed by covariates that carry no information. The classical
  models (Holt-Winters, AutoTheta, AutoARIMA) add 15% to 30%. Basin is the
  fastest there too (5.8 ms).
- **NASA prognostics data.** On real measurements that had no part in
  training or in the synthetic data, Basin is third on the median forecast,
  6% behind Timestral, and best on four of the twelve datasets. Its
  quantiles are last of the four: on 5% of the cases its bands are far too
  wide. It is the fastest model there as well (6.0 ms). Two datasets were
  added on 2026-12-07 (small satellite power, lap joint fatigue cracks);
  the scores above are of the twelve before them. After training round 2
  Basin is fifth of the pretrained models on fourteen datasets: its
  quantiles are much better, its median forecast is 5% worse because of 17
  forecasts that run away ([round 2](NASA_PROGNOSTICS_ROUND2.md)).

## The benchmarks

| Document | Benchmark |
|---|---|
| [HOLDOUT_SET.md](HOLDOUT_SET.md) | Forecasts of the holdout tables: independent of the training data, from the same generator. Also compares Holt-Winters and the naive forecast. |
| [HOLDOUT_SET_ROUND2.md](HOLDOUT_SET_ROUND2.md) | The same benchmark for the weights after training round 2, on the holdout tables of the round-2 dataset (2026-12-07). Adds Chronos-3 small. Not comparable with the round-1 figures. |
| [FAKEBENCH_TS.md](FAKEBENCH_TS.md) | [FakeBench-TS](https://github.com/JeanLuc-Oudshoorn/fakebench-ts): random walks, where the best forecast is known exactly. Accuracy, uncertainty bands, meaningless covariates and speed. |
| [NASA_PROGNOSTICS.md](NASA_PROGNOSTICS.md) | Twelve datasets of the NASA Prognostics Data Repository, weights after epoch 3 (training round 1): real measurements with no part in training or in the synthetic data. Median forecast and quantiles per dataset and overall, against Holt-Winters, AutoTheta, AutoARIMA and the naive forecast, and the time of one forecast. |
| [NASA_PROGNOSTICS_ROUND2.md](NASA_PROGNOSTICS_ROUND2.md) | The same benchmark for the weights after training round 2, on fourteen datasets (2026-12-07), with a case-by-case comparison against round 1. Adds Chronos-3 small. |
| [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md) | Basin-Tiny (29.8 million parameters, 2026-12-30) against Timestral-28M, Chronos-3 tiny, TSFM-1-28M, Simons-25M, Holt-Winters and AutoTheta: the fourteen NASA datasets (`0.7264` nMASE, `11 of 14` best — on par with 473M Chronos-3-base), the sixteen-dataset operational sensor benchmark (`0.5551` nMASE, `6 of 16` best) and the fifteen-source validation set (`val_add_v5`), nMASE and nCRPS per dataset and overall. |
| [BASIN_215M_BENCHMARK.md](BASIN_215M_BENCHMARK.md) | Basin-215M (214.7 million parameters, 2026-12-27) against Chronos-3-base (473M), Chronos-3-small (156M), Timestral-209M, Simons-178M, TSFM-1-224M, Simons-297M, TimeH2O-v1, Holt-Winters and AutoTheta across NASA PCoE (14 datasets), the operational sensor benchmark (16 datasets) and `val_add_v5` (15 sources), nMASE and nCRPS per dataset and overall. |
| [OPERATIONAL_BENCHMARK.md](OPERATIONAL_BENCHMARK.md) | The operational sensor benchmark in full (stage 17, 2026-12-20): sixteen public CC BY 4.0 and CC0 recordings of machining, motors, pumps, turbines, drives, batteries and a building, gathered in one search after Basin-Tiny's training and run once, to support the NASA result on more data. Results by group and dataset, latency and limits. |
| [BASIN_TINY_PYTORCH_LATENCY.md](BASIN_TINY_PYTORCH_LATENCY.md) | (The first Basin-Tiny, 29.6M, superseded by the 29.8M model of the README; its kernels are in `src/16_basin_tiny_kernels`.) Latency of its pure-PyTorch implementation (2026-12-18): 21.3 ms on the GPU and 70.9 ms on the CPU per forecast, 36% and 11% below the code it started from, with the forecasts bit-identical to the research code. What was changed, what failed, how the equality was verified, and the numerical contract for the Triton and CUDA-graph stages. |
| [BASIN_TINY_TRITON_LATENCY.md](BASIN_TINY_TRITON_LATENCY.md) | (The first Basin-Tiny, 29.6M.) Latency of its Triton implementation (2026-12-18): 3.3 ms per forecast on the GPU, 6.4 times faster than the pure-PyTorch version and about 10 times faster than the original code, with the forecasts bit-identical to the research code. Where the time goes (launch-bound), what changed, what failed, how the equality was verified, and two rare defects found by random tests. |
| [BASIN_TINY_FULL_LATENCY.md](BASIN_TINY_FULL_LATENCY.md) | (The first Basin-Tiny, 29.6M.) Latency of its full custom version (2026-12-18): the Triton kernels replayed from CUDA graphs, 1.5 ms per forecast on the GPU, 2.3 times faster than the Triton version and 15 times faster than the pure PyTorch version, forecasts bit-identical to the research code. What makes it fast (one graph per request shape, the head beside the layers, zero-copy host I/O), where the time goes, the experiments that did not help, verification, and (2026-12-28) how it stays bit-identical to plain PyTorch on every GPU type: a request shape the kernels do not match on a GPU runs recorded plain PyTorch (RTX 4090 and RTX 5090 results). |
| [BASIN_TINY_LATENCY.md](BASIN_TINY_LATENCY.md) | Latency of Basin-Tiny (29.8M, 2027-01-01): the four implementations (eager PyTorch, Triton kernels, plain-PyTorch graphs, Triton graphs; CPU in plain PyTorch) over all 4,985 NASA cases by history length, the research code's exact bits, what the time is, what was tried (an own MKL-order kernel, more threads, a second stream), the same model on a rented RTX 4090 and RTX 5090, the tests of `load_model()`, and why it is not ten times faster than the fastest tiny peer |
| [BASIN_215M_PYTORCH_LATENCY.md](BASIN_215M_PYTORCH_LATENCY.md) | Latency of Basin-215M's plain-PyTorch implementation (2026-12-27): about 30% below the research code on the GPU, with the forecasts bit-identical to the research code on the GPU and on the CPU. What was changed, what failed, how the equality was verified. |
| [BASIN_215M_FULL_LATENCY.md](BASIN_215M_FULL_LATENCY.md) | Latency of Basin-215M's Triton and CUDA-graph implementations and the one-model release (2026-12-28): median per forecast on an RTX 5070, and on a rented RTX 4090 and RTX 5090 (bit-identical to the research code on each), start-up cost on a new machine, what bounds the speed (cuBLAS matrix products), the experiments that did not help, the CPU (a second thread team for the large matrix products: 272 ms to 213 ms, same bits), verification. |
| [LATENCY_COMPARISON.md](LATENCY_COMPARISON.md) | The time of one forecast of all fifteen models of the benchmark table (2026-12-28; Basin-Tiny 29.8M added 2027-01-01: `4.0 ms` with kernels, `4.4 ms` from plain-PyTorch graphs, `16.6 ms` eager, `54.1 ms` on the CPU), measured by one script on the same desktop (the other models on 2026-12-28; Basin-Tiny's session ran 6 to 11% slower, as Simons-25M timed beside it shows): CPU, plain PyTorch on an RTX 5070 and custom kernels, with every variant the packages offer (bf16 and float32, Chronos-3's Triton kernels and `torch.compile`, TimeH2O's kernel on and off), per-length medians, the dtype each model runs in, and the reason Basin-Tiny and Basin-215M take about the same time in plain PyTorch. |
| [Basin-Tiny stage log](../../src/21_basin_tiny_v2_kernels/FULL_LOG.md) | Basin-Tiny (29.8M) made faster with the research code's exact bits (2026-12-31 and 2027-01-01): the implementations (plain, Triton, plain-PyTorch graphs, Triton graphs), the exactness checks on all 13,306 benchmark cases, the CPU experiments (thread-team split, threads, pinning, cached weights), the arithmetic of the floor (a median forecast is 12.4 GFLOP of matrix products) and why ten times the speed of the fastest tiny peer is not reachable in float32 with the same bits. |

## Former benchmarks: real-world reference data

Two collections of real data were benchmarks until 2026-11-29. Since then
the generator that imitates real data is fitted to them, and they may be
used for training, so later models are tuned to them. Their reports have
moved to [docs/real_data_reference](../real_data_reference/README.md). The
results below are of the weights after epoch 3, measured before that, and
remain a fair test of that model only.

| Data | What it measures | Basin | Timestral | TimeH2O-v1 | Chronos-2 |
|---|---|---|---|---|---|
| [Operational data](../real_data_reference/OPERATIONAL_DATA.md) | Median MASE on four public operational datasets (caster / CATS / cloud monitoring / UCR; lower is better) | 3.63 / 9.72 / 2.38 / 2.05 | **3.11** / **9.19** / 2.08 / 1.66 | 3.23 / 9.56 / 2.17 / **1.57** | 3.53 / 9.73 / **2.08** / 1.60 |
| [IND-Eval](../real_data_reference/IND_EVAL.md) | Error of the median forecast on eight sources of industrial data, over that of the seasonal-naive forecast (below 1 is better than seasonal naive) | 0.743 | 0.671 | **0.669** | 0.744 |

- **Operational data.** On real operational data from elsewhere Basin
  is behind the best published model at forecasting, by 6% to 30%
  depending on the dataset, and ahead of Holt-Winters and the naive forecast
  on three of the four datasets. At detecting anomalies the four pretrained
  models are close to each other.
- **IND-Eval.** On real industrial data Basin is level with Chronos-2 and 11%
  behind Timestral and TimeH2O-v1, and 26% better than the seasonal-naive
  forecast. It is weakest on series with a daily cycle (electricity, solar).
  On a few hundred of the 162,244 series its outer quantiles are far too
  wide at the end of the forecast.

Their place as the test on real data is taken by the
[NASA prognostics benchmark](NASA_PROGNOSTICS.md) of stage 14, whose data has
no part in training or in fitting the generator.
