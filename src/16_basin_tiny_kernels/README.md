# Basin-Tiny inference kernels

Inference code for Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.62M parameters), optimized for forecast latency without
changing a single forecast value. This folder is stage 16; the research code it must reproduce is `src/15_basin_tiny`
(model_v9, surgical_copy_trend, infer_v9) plus the guard of `src/05_model_training/guardrails.py`. It holds two versions of the
same model, in three levels:

* `basin_tiny_pytorch.py`: eager PyTorch, CPU or GPU (log: `OPTIMIZATION_LOG.md`);
* `basin_tiny_triton.py`: custom Triton kernels for an NVIDIA GPU, on top of the first (log: `TRITON_LOG.md`). The same
  `load_model` / `forecast_one` interface; `import basin_tiny_triton as bt`;
* `basin_tiny_full.py`: the Triton kernels recorded as CUDA graphs, one per request shape, with the independent parts of the model running at the same time and the
  history and the result moving through page-locked memory without copy-engine transfers (log: `FULL_LOG.md`). The same interface; `import basin_tiny_full as bt`.
* `cpu_split.py` (the CPU implementation `pytorch-split` of `basin_tiny.py`): the large float32 matrix products of the pure module on two thread teams, same bits (section "CPU" of `FULL_LOG.md`).

**What ships is one model, `basin_tiny.py`**: `load_model(path)` loads a release folder (`config.json` + `model.safetensors`,
built by `make_release.py`) or the training checkpoint, takes the fastest of the three implementations that loads on this machine
(`full`, then `triton`, then `pytorch`), and checks it at load time: six synthetic requests (three-call and one-call histories,
a history longer than the model reads, 0 to 5 covariates, gaps) must give the same bits as the plain-PyTorch pipeline on the same
device, or it moves on to the next implementation. There is no tolerance: the forecasts are the bits of plain PyTorch on the GPU
they run on, whichever GPU that is. The kernels copy the order of the additions of the RTX 5070 they were written on; another GPU
type adds up in another order (plain PyTorch's own bits differ there too), so every new request shape is checked once: the
Triton forward must give plain PyTorch's bits for it on this GPU, else that shape runs plain PyTorch, recorded as a CUDA graph as
well (exact by construction, about 2 to 4 times slower than the kernels, `model.shape_modes` counts the shapes of each kind;
results on an RTX 4090 and an RTX 5090 in `docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md`). `model.forecast(context, covariates)` returns the (9, 112) quantiles;
`model.backend` says what runs; `model.warmup(lengths, covariates)` records graphs ahead of time. The first start on a machine
compiles the Triton kernels (30–50 s on an RTX 5070; Triton keeps them on disk, every later start takes about 5 s). CUDA graphs
cannot be shipped (they hold addresses of the process that recorded them); they are recorded on the first request of a shape
(about 70 ms).

```python
from basin_tiny import load_model

model = load_model("results/basin_tiny_release/basin-tiny")  # or the .pt checkpoint
quantiles = model.forecast(context, covariates)  # (9, 112)
```

The three implementation files can also be used directly:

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
| `basin_tiny.py` | The entry point that ships: `load_model` (release folder or checkpoint; `backend="auto"` picks the fastest implementation that passes the load-time check), `forecast`, `warmup`, `write_release`. Also has `forecast_one` / `predict_batch` with the interface of the implementation files, so every test tool below runs on it (`--module basin_tiny.py`). |
| `make_release.py` | Builds the release folder `results/basin_tiny_release/basin-tiny/`: config.json, model.safetensors (checked tensor by tensor against the checkpoint), the four code files, a README. |
| `cold_start.py` | First start of the release in fresh processes (empty Triton cache, then warm): time to a loaded model, first and later request of every benchmark length, GPU memory, cache size. |
| `cross_gpu_check.py` | 250 random NASA cases and 250 random operational-benchmark cases: `make` stores them with this machine's forecasts, `check` forecasts them on another machine and compares the released model with the research code there (the guarantee: identical bits) and with the reference machine (identical forecasts, differences in units of the history's standard deviation), and reports how the request shapes ran (`shape_modes`), the graphs and the latency. `score_cross_gpu.py` scores the saved forecasts (nMASE, nCRPS). |
| `cpu_split.py`, `cpu_split_test.py` | The CPU implementation `pytorch-split`: every large float32 matrix product cut in two and run by two thread teams (a helper thread with its own OpenMP team), each product shape compared once with the whole product, a timing at load to decide whether it pays (`BASIN_CPU_SPLIT=0` turns it off). `cpu_split.py` is the same file as in `src/19_basin_215m_kernels`. `cpu_split_test.py`: 300 random product shapes with and without bias, 2-D to 4-D inputs, NaN and infinity values, concurrent callers, a failing helper. |
| `modes_test.py` | The exactness rule: shapes forced onto plain PyTorch (`force_pure`, as after a failed shape check), one flipped bit in the kernels' output, and forecasts that are one bit off or that do not repeat themselves in the start-up check: the forecasts must be plain PyTorch's bits in every case, the faulty ones must be found. |
| `basin_tiny_pytorch.py` | The model and the forecast pipeline in one file. Eager PyTorch only (`torch`, `numpy`), CPU or GPU. |
| `basin_tiny_triton.py` | The same model with the layers, the copy/trend head, the prelude and the decode as Triton kernels (about 60), GPU only; imports `basin_tiny_pytorch.py` for the pipeline and for the configurations it was not verified for. |
| `basin_tiny_full.py` | The full custom version: the forward of the Triton module recorded as a CUDA graph per request shape (upload, kernels, download in one graph), the part of the copy/trend head that needs the history only beside the layers, the first of the three calls of a short history beside the other two, zero-copy host I/O. Needs `basin_tiny_triton.py`; falls back to it for everything it cannot replay. |
| `full_unit.py` | Tests of the graph layer: replays after other shapes were freed and the free memory overwritten with NaN, eager requests between replays, graphs dropped and rebuilt, the path without zero copy. |
| `graph_timeline.py` | The GPU timeline of a graph replay (span, busy time, idle gaps, every kernel); `graph_scan.py`: the same summary for every shape of the benchmark grid (finds shapes that schedule badly); `clock_check.py`: the GPU clock against the host clock; `graph_cost.py`: first-request cost of the shapes of the benchmark set and the memory of the graphs. |
| `triton_unit.py` | Unit and stage tests of the Triton kernels: exact-order sums (`lsum`), chained blocks (`block`), trends, pattern lookup, the head's functions one by one on captured real inputs (`stage:NAME`), decode, prelude. |
| `quick_check.sh` | The gate that ran before every commit of the Triton module (about 4 minutes): parity, whole-model fuzz, head fuzz (`--final-only`), unit / stage / block / features tests. |
| `tune_tiles.py` | Measures tile, warp and stage choices of the layer kernels (every configuration is checked to give the same bits) and prints the table used by the module. |
| `profile_triton.py` | CPU time per stage of one Triton forward. |
| `kernel_inventory.py` | GPU kernels of one forecast by kind and time (profiler). |
| `kernel_timeline.py` | The kernels of one forecast in launch order with their GPU durations and the idle time before each (profiler); shows which kernels the time is in once launches no longer cost. |
| `graph_probe.py` | Captures the forward of the Triton module in a CUDA graph (no change to the module needed), replays it on new data and compares bit for bit with the eager forward; reports eager and replay time. |
| `reduce_order.py` | Probe of the order of the additions in PyTorch's CUDA `sum` (the emulation `_lsum` is derived from it). |
| `FULL_LOG.md` | The full custom stage: how a request runs, what a graph holds on to, every change with its effect, platform measurements (WSL2), what was tried and rejected, what is left, verification. |
| `TRITON_LOG.md` | The Triton stage: how the rounding is kept, every change with its effect, what was tried and rejected, measurements, verification. |
| `requests_set.py` | The fixed request sets: `parity` (260 requests: real NASA and validation cases plus synthetic edge cases) and `bench` (120 real requests, 20 per context length). |
| `make_oracle.py` | Runs the original research code on the parity set and stores its forecasts (`results/basin_tiny_kernels/oracle_<device>.npz`). |
| `parity.py` | Compares the module with the stored forecasts, bit for bit (single requests and batched calls). |
| `fuzz.py` | Random requests (lengths 2 to 2600, 0 to 7 covariates, gaps, scales, batches, variate masks) through the research code and the module, compared bit for bit. |
| `deep_parity.py` | Compares the internal tensors of the research code and the module (blocks, attention and feed-forward outputs, features, the copy/trend head's functions), not only the forecast: a last-bit difference inside the model usually does not reach the forecast. The most sensitive check. |
| `head_fuzz.py` | The copy/trend head alone: random inputs of many shapes (rows, variates, steps, wide dynamic range) through the research head and the module's, every function compared bit for bit (`--final-only`: its result only, for the Triton head, whose functions are not the research code's). Much faster than whole-model runs at finding shape-dependent differences in sums, scans and rounding; the most sensitive test of the Triton version. |
| `edge_cases.py` | Float64 and non-contiguous arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the model's maximum length. |
| `full_eval.py` | Every NASA benchmark case (4,985), operational-benchmark case (4,330) and validation case (3,058), forecast by both, compared bit for bit (`--repeat N`: every one of N calls, the later ones replay graphs), with the benchmark scores of both. Run with `BASIN_TINY_FORCE_PURE=all` (or `some`) to test the plain-PyTorch path of shapes on which the kernels would not match. |
| `unit_head.py` | Replays real inputs of one function of the copy/trend head through the committed version and the working tree; localises a mismatch to one function. |
| `bench_latency.py` | Latency of one forecast (history in, forecast out, including transfers and the guard); A/B mode against any git revision (`--ref`, `--ref-file` for another file of that revision), `--module` for the Triton file. |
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
* `basin_tiny_pytorch.py` is eager PyTorch only: no `torch.compile`, no CUDA graphs, no Triton or CUDA extensions. The Triton
  file adds Triton kernels (no CUDA graphs: that is the next stage) and keeps the same rule for what it computes: the forecasts are
  bit-identical, checked by `quick` runs of parity, fuzz and the unit tests before every commit and by `full_eval.py --module` on the
  8,043 benchmark cases. A Triton kernel replaces PyTorch operations only if it performs the same float operations in the same order
  (`TRITON_LOG.md`, "How the rounding is kept").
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

# the Triton version (GPU only): the same checks with --module
python src/16_basin_tiny_kernels/parity.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --batched
python src/16_basin_tiny_kernels/fuzz.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --n 300
python src/16_basin_tiny_kernels/triton_unit.py lsum block trends decode decode_fuzz prelude stage:forward stage:_readout_all --n 30
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --ref HEAD     --ref-file src/16_basin_tiny_kernels/basin_tiny_triton.py      # A/B against the committed Triton file
```

GPU numbers are launch-bound (the GPU is idle about 70% of the time), so timings are only comparable when nothing
else is using the CPU.
