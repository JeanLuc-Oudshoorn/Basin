# Basin-Tiny inference kernels

Pure-PyTorch inference code for Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters), optimized for forecast
latency without changing a single forecast value. This folder is stage 16; the research code it must reproduce is
`src/15_basin_tiny` (model_v9, surgical_copy_trend, infer_v9) plus the guard of `src/05_model_training/guardrails.py`.

```python
import torch
from basin_tiny_pytorch import load_model, forecast_one

device = torch.device("cuda")  # or "cpu"
model = load_model(
    "results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt", device
)
quantiles = forecast_one(
    model, device, context, covariates
)  # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
```

`context` is a float32 vector (NaN = missing); `covariates` is a float32 array of shape (K, L) on the same time axis, or `None`.

## Files

| File | What it is |
|---|---|
| `basin_tiny_pytorch.py` | The model and the forecast pipeline in one file. Eager PyTorch only (`torch`, `numpy`), CPU or GPU. The file that was optimized. |
| `requests_set.py` | The fixed request sets: `parity` (260 requests: real NASA and validation cases plus synthetic edge cases) and `bench` (120 real requests, 20 per context length). |
| `make_oracle.py` | Runs the original research code on the parity set and stores its forecasts (`results/basin_tiny_kernels/oracle_<device>.npz`). |
| `parity.py` | Compares the module with the stored forecasts, bit for bit (single requests and batched calls). |
| `fuzz.py` | Random requests (lengths 2 to 2600, 0 to 7 covariates, gaps, scales, batches, variate masks) through the research code and the module, compared bit for bit. |
| `deep_parity.py` | Compares the internal tensors of the research code and the module (blocks, attention and feed-forward outputs, features, the copy/trend head's functions), not only the forecast: a last-bit difference inside the model usually does not reach the forecast. The most sensitive check. |
| `head_fuzz.py` | The copy/trend head alone: random inputs of many shapes (rows, variates, steps, wide dynamic range) through the research head and the module's, every function compared bit for bit. Much faster than whole-model runs at finding shape-dependent differences in sums and scans. |
| `edge_cases.py` | Float64 and non-contiguous arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the model's maximum length. |
| `full_eval.py` | Every NASA benchmark case (4,985) and validation case (3,058), forecast by both, compared bit for bit, with the benchmark scores of both. |
| `unit_head.py` | Replays real inputs of one function of the copy/trend head through the committed version and the working tree; localises a mismatch to one function. |
| `bench_latency.py` | Latency of one forecast (history in, forecast out, including transfers and the guard); A/B mode against any git revision (`--ref`). |
| `profile_stages.py` | Operations and CPU time per stage of one forecast (where the launches go). |
| `OPTIMIZATION_LOG.md` | Every change: what it was, what it measured, whether it was kept, and what was tried and rejected. |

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
  (float32; the original's CPU output depends on the thread count, so the stored outputs and the full runs use 6 threads;
  the module also matches the original at 4 and 12 threads when both run at the same count).
* Eager PyTorch only: no `torch.compile`, no CUDA graphs, no Triton or CUDA extensions (those are later stages).
* **Elementwise operations can be merged, fused and shared freely. Sums, scans (`cumsum`), softmax and matrix products must keep the
  research code's tensor shapes, batch sizes and memory layout**: PyTorch picks the order of the additions from them (rows
  longer than 128 values are summed with vectorised loads whose alignment depends on the row's position; scans and batched
  products switch algorithm with size), so a "merged" version can differ in the last bit while every end-to-end check still
  passes. Three such cases were found and undone (entries 14 and 16 of `OPTIMIZATION_LOG.md`); `deep_parity.py` and
  `head_fuzz.py` exist to see them.
* The final end-to-end check is not enough on its own: use `deep_parity.py` (internal tensors) and `head_fuzz.py`.

## Workflow

```bash
# once per device (and per torch/CUDA version): store the original's forecasts
python src/16_basin_tiny_kernels/make_oracle.py --device cuda     # WSL
python src/16_basin_tiny_kernels/make_oracle.py --device cpu --threads 6

# after every change
python src/16_basin_tiny_kernels/parity.py --device cuda --batched
python src/16_basin_tiny_kernels/parity.py --device cpu --threads 6 --batched
python src/16_basin_tiny_kernels/unit_head.py --device cuda --ref HEAD --funcs forward   # which function, if one differs
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --ref HEAD               # A/B against the last commit

# before a release
python src/16_basin_tiny_kernels/deep_parity.py --device cuda --set parity bench val4 nasa
python src/16_basin_tiny_kernels/deep_parity.py --device cuda --set fuzz fuzzbatch --n 300 --seed 5
python src/16_basin_tiny_kernels/head_fuzz.py --device cuda --n 5000 --seed 1
python src/16_basin_tiny_kernels/fuzz.py --device cuda --n 1500
python src/16_basin_tiny_kernels/edge_cases.py --device cuda
python src/16_basin_tiny_kernels/full_eval.py --device cuda
```

GPU numbers are launch-bound (the GPU is idle about 70% of the time), so timings are only comparable when nothing
else is using the CPU.
