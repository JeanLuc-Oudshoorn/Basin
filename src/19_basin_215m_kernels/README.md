# Basin-215M inference kernels

Inference code for Basin-215M (`basin_215m_v9_grand/best_head.pt`, 214.7M parameters), optimized for forecast latency without
changing a single forecast value. This folder is stage 19; the research code it must reproduce is `src/18_basin_220m/model_220m.py`
(model, copy/trend head, boundary head) with the pipeline of `src/15_basin_tiny/infer_v9.py` and the benchmark's history bound of
`src/18_basin_220m/eval_utils_220m.py`. It is built in the same three levels as Basin-Tiny (`src/16_basin_tiny_kernels`):

* **`basin_215m_pytorch.py`: plain eager PyTorch, CPU or GPU** (log: `OPTIMIZATION_LOG.md`);
* **`basin_215m_triton.py`: the same forecasts with generated Triton kernels** for everything element-wise (log: `TRITON_LOG.md`; needs
  `basin_215m_pytorch.py`, `tape.py`, `fuse.py`, `fuse_group.py`; `load_model` and `forecast_one` work as in the pure module);
* the Triton version replayed from CUDA graphs (to do; `graph_probe.py` shows that the pure module is capturable as it is, and the
  Triton plan is capturable too, bit for bit).

```python
import torch
from basin_215m_pytorch import load_model, forecast_one

device = torch.device("cuda")  # or "cpu"
model = load_model("results/basin_220m/basin_215m_v9_grand/best_head.pt", device)
quantiles = forecast_one(
    model, device, context, covariates
)  # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
```

`context` is a float32 vector (NaN = missing); `covariates` is a float32 array of shape (K, L) on the same time axis, or `None`.

## Result of level 1 (plain PyTorch)

On the RTX 5070 (WSL2, float32) one forecast takes a median of **25.3 ms** against **36.8 ms** for the research code run the way the
published scores were made: **31% less time** (paired, interleaved A/B: 0.689), with forecasts identical in every raw bit on the GPU and
on the CPU (260 + 64 parity requests, 1,000+ fuzzed requests, the NASA, operational and validation sets). Measured in the same run,
Basin-Tiny's pure-PyTorch module takes 23.0 ms: Basin-215M is 9 to 10% slower. Details, the per-length table and the verification:
`docs/benchmark_results/BASIN_215M_PYTORCH_LATENCY.md`; what was tried, kept and rejected: `OPTIMIZATION_LOG.md`.

## The recipe being timed

The reported Basin-215M scores come from `eval_220m_full.py --no-up128`, and this is what `forecast_one` does:

* the model runs in **float32** (no autocast), **one** model call per request on the mirror pair `[+x, -x]`;
  the quantiles are combined as `0.5 * (q(+x) - flip(q(-x)))` and made monotone;
* **no** short-context upsampling (Basin-Tiny needs three calls for histories of 128 steps or fewer; this model needs one at every
  length from 2 to 2,048 steps; longer histories are cut to their last 2,048 steps);
* the forecast is bounded by the history (`guard`, **reach 10**, no hold rule: the benchmark's `guarded_all`); the architecture
  document says 4 times the spread, the code that produced the published scores uses 10;
* a request without covariates carries one masked NaN covariate row.

## Rules

* Every committed change keeps the forecasts identical to the research code **in every raw bit** (not only in value: +0.0 and -0.0
  count as different) on the GPU; the checks below compare `uint32` views.
* `basin_215m_pytorch.py` is eager PyTorch only: no `torch.compile`, no CUDA graphs, no Triton or CUDA extensions.
* **Elementwise operations can be merged, fused and shared freely. Sums, scans, softmax and matrix products must keep the research
  code's tensor shapes**, with one measured exception: sums over at most 256 values can be stacked while the number of outputs stays
  below 16 (`OPTIMIZATION_LOG.md`, "Facts"); the module falls back to the research code's calls for bigger batches. A matrix product
  is never merged with another (concatenating weights changes the bits for 455 of 460 tested row counts).
* The end-to-end check is not enough on its own: `head_fuzz.py` and `features_fuzz.py` compare the stages against the research
  functions on random inputs, which finds shape-dependent differences in sums that a forecast hides.

## Files

| File | What it is |
|---|---|
| `basin_215m_pytorch.py` | The model and the forecast pipeline in one file (`load_model`, `forecast_one`, `predict_batch`). The module tree has the research model's names, so the checkpoint loads with `strict=True`. |
| `research.py` | The research code run as the reported recipe, with the same functions (`load_model`, `forecast_one`, `predict_batch`): the reference for every tool below. |
| `requests_set.py` | The fixed request sets, the same as for Basin-Tiny: `parity` (260 real and synthetic requests) and `bench` (120 real requests, 20 per history length 64 ... 2,048, 0 to 5 covariates). |
| `make_oracle.py` | Runs the research code on the parity requests (and 64 batched calls) and stores its forecasts (`results/basin_215m_kernels/oracle_<device>.npz`). |
| `parity.py` | Compares the module with the stored forecasts, on raw bits (single requests and batched calls). |
| `fuzz.py` | Random whole-model requests (history 2 to 2,600 steps, 0 to 7 covariates, gaps, scales, batches, variate masks) through the research code and the module. |
| `head_fuzz.py` | The copy/trend head alone: random series of 16 to 2,048 steps, masks and hidden states; the 14 feature outputs and the fused forecast must be identical. |
| `features_fuzz.py` | The patch-feature stage and the boundary inputs against the research functions. |
| `edge_cases.py` | Float64 and non-contiguous arrays, 1-, 2- and 16-step histories, all-NaN, infinities, constants, a history over the maximum. |
| `full_eval.py` | Every NASA (4,985), operational (4,330) and validation (3,991) case through both, raw bits and scores; `--reproduce` also runs the research code the way the benchmark does. |
| `bench_latency.py` | Latency of one forecast on the bench set (median over requests), paired A/B against another module file or a git revision (`--ref`, `--ref-module`), `--min-len` / `--min-k` filters. |
| `profile_stages.py`, `profile_research.py` | Launching operations and CPU time per stage of the module / of the research code. |
| `kernel_inventory.py`, `cpu_ops.py` | GPU kernels by kind and time; ATen operations by CPU time. |
| `lag_timeline.py`, `tail_timeline.py` | Where the GPU is behind the CPU (CUDA events at stage boundaries; profiler timeline). |
| `basin_215m_triton.py`, `tape.py`, `fuse.py`, `fuse_group.py` | The Triton version: `tape.py` records the ATen operations of a forward per shape and replays them as straight-line Python; `fuse.py` / `fuse_group.py` fuse the element-wise operations and the data movement into generated Triton kernels (written to `_generated/`, or `BASIN_KERNEL_DIR`); `basin_215m_triton.py` is the model that does it and checks every shape against the pure forward. |
| `tape_check.py`, `triton_unit.py` | The Triton model against the pure one: every plan (`--sections` shows its items), and the layer methods call by call. |
| `graph_probe.py`, `triton_gemm_probe.py` | Measurements for the next stage: CUDA-graph capture of the module; a Triton float32 product against cuBLAS. |
| `OPTIMIZATION_LOG.md`, `TRITON_LOG.md` | Every change: what it was, what it measured, what was found about the platform. |

## Workflow

```bash
python src/19_basin_215m_kernels/make_oracle.py --device cuda     # once per device and torch version (WSL)
python src/19_basin_215m_kernels/parity.py --device cuda --batched
python src/19_basin_215m_kernels/head_fuzz.py --n 500 --max-b 2   # the head, single request
python src/19_basin_215m_kernels/features_fuzz.py --n 400
python src/19_basin_215m_kernels/fuzz.py --device cuda --n 300
python src/19_basin_215m_kernels/edge_cases.py --device cuda
python src/19_basin_215m_kernels/bench_latency.py --device cuda --ref-module src/19_basin_215m_kernels/research.py   # paired A/B
python src/19_basin_215m_kernels/full_eval.py --device cuda --sets nasa ops val5 --reproduce
# the Triton version: a shape is compiled on its second call and replayed from its third, so call each request 3 times
python src/19_basin_215m_kernels/fuzz.py --module src/19_basin_215m_kernels/basin_215m_triton.py --n 300 --repeat 3
python src/19_basin_215m_kernels/edge_cases.py --module src/19_basin_215m_kernels/basin_215m_triton.py --repeat 3
python src/19_basin_215m_kernels/full_eval.py --module src/19_basin_215m_kernels/basin_215m_triton.py --sets nasa ops val5 --repeat 3
python src/19_basin_215m_kernels/bench_latency.py --module src/19_basin_215m_kernels/basin_215m_triton.py --ref-module src/19_basin_215m_kernels/basin_215m_pytorch.py
```

GPU numbers are launch-bound for histories up to about 256 steps (the GPU is idle most of the time) and compute-bound beyond: the
float32 matrix products of the 16 layers take 17 ms at 512 steps with 5 covariates. Timings are only comparable when nothing else
uses the CPU; the interleaved A/B ratio is the figure to trust.
