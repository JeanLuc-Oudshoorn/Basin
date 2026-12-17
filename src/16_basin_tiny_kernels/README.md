# Basin-Tiny inference kernels

Pure-PyTorch inference code for Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters), optimized for forecast
latency without changing a single forecast value. This folder is stage 16; the research code it must reproduce is
`src/15_basin_tiny` (model_v9, surgical_copy_trend, infer_v9) plus the guard of `src/05_model_training/guardrails.py`.

| File | What it is |
|---|---|
| `basin_tiny_pytorch.py` | The model and forecast pipeline in one file. Eager PyTorch only (`torch`, `numpy`), CPU or GPU. The file being optimized. |
| `requests_set.py` | The fixed request sets: `parity` (260 requests, real and synthetic edge cases) and `bench` (120 real requests, 20 per context length). |
| `make_oracle.py` | Runs the original research code on the parity set and stores its forecasts (`results/basin_tiny_kernels/oracle_<device>.npz`). |
| `parity.py` | Compares the module with the stored forecasts, bit for bit (single requests and batched calls). |
| `bench_latency.py` | Latency of one forecast (history in, forecast out, including transfers and the guard); A/B mode against any git revision. |
| `OPTIMIZATION_LOG.md` | Every change tried: what it was, what it measured, and whether it was kept. |

## The recipe being timed

The scores reported for Basin-Tiny come from this procedure, and it is what is timed:

* each request runs as a mirror pair `[+x, -x]` in one batch; the quantiles are combined as `0.5 * (q(+x) - flip(q(-x)))`;
* contexts of 128 steps or fewer also run on a 2x linearly upsampled context (two more model calls, the second
  conditioned on the first one's forecast), blended 50/50 with the plain forecast;
* the forecast is bounded by the history (`guard`, reach 4, no hold rule);
* a request without covariates carries one masked NaN covariate row.

Contexts longer than 128 steps need one model call; shorter ones need three, so they cost about three times as much.

## Rules

* Every committed change keeps the forecasts bit-identical to the original on GPU (bf16 autocast, WSL) and on CPU
  (float32, 6 threads: CPU results depend on the thread count, so parity is defined at 6 threads).
* Eager PyTorch only: no `torch.compile`, no CUDA graphs, no Triton or CUDA extensions (those are later stages).

## Workflow

```bash
# once per device (and per torch/CUDA version): store the original's forecasts
python src/16_basin_tiny_kernels/make_oracle.py --device cuda     # WSL
python src/16_basin_tiny_kernels/make_oracle.py --device cpu --threads 6

# after every change
python src/16_basin_tiny_kernels/parity.py --device cuda --batched
python src/16_basin_tiny_kernels/parity.py --device cpu --threads 6 --batched
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --ref HEAD   # A/B against the last commit
```

GPU numbers are launch-bound (the GPU is idle about 70% of the time), so timings are only comparable when nothing
else is using the CPU.
