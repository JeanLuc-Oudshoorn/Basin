# Time of one forecast: Basin and 13 published models on a desktop GPU and CPU

**Date:** 2026-12-28, Basin-Tiny (29.8M, the model of the README now) added 2027-01-01 · **Code:** `src/20_latency_study/` (harness `latency_all.py`, resumable driver `run_all.sh`, these tables from
`report_tables.py`) · **Raw results:** `results/latency_study/` (git-ignored; one JSON per configuration with the median, mean, percentiles,
the time of every call, the environment and the state of the machine at start and end)

Every model of the README's benchmark table was timed by one script, in the same way, on the same machine, with nothing else running: an
AMD Ryzen 5 7600X3D (6 cores, 12 threads) and an NVIDIA RTX 5070 (12 GB) under WSL2, torch 2.12.0+cu130 and Triton 3.7.0 (the Chronos-3
kernels need torch 2.14.1+cu130 and Triton 3.8.0, a second virtual environment). Where a package ships more than one version of a model
(plain PyTorch, custom kernels, torch.compile, another precision), every version was timed.

## Summary

| Model | Group | NASA nMASE (14 datasets) | Operational sensor nMASE (16 datasets) | CPU | GPU, plain PyTorch | GPU, custom kernels |
|---|---|---:|---:|---:|---:|---:|
| **Basin-215M** (214.7M) | Medium | **0.713** | **0.542** | **213 ms** | 21.5 ms | **12.9 ms** |
| Chronos-3-base (473M) | Large | **0.726** | **0.555** | 2.2 s | 117 ms | 96.3 ms |
| **Basin-Tiny** (29.8M) | Tiny | **0.726** | **0.555** | 54.1 ms | 16.6 ms | **4.0 ms** |
| Chronos-3-small (156M) | Medium | 0.732 | 0.563 | 582 ms | 67.5 ms | 56.1 ms |
| Timestral-209M (209M) | Medium | 0.738 | 0.549 | 334 ms | 50.4 ms | – |
| Timestral-28M (28M) | Tiny | 0.760 | 0.576 | 68.5 ms | 31.7 ms | – |
| Chronos-3 tiny (25M) | Tiny | 0.764 | 0.586 | 88.7 ms | 31.6 ms | 27.2 ms |
| Simons-178M (178M) | Medium | 0.767 | 0.574 | **213 ms** | **13.8 ms** | – |
| TSFM-1-224M (224M) | Medium | 0.770 | 0.570 | 392 ms | 81.2 ms | – |
| Simons-297M (297M) | Large | 0.771 | 0.580 | **321 ms** | **14.7 ms** | – |
| TimeH2O-v1 (108.8M) | Medium | 0.773 | 0.561 | 445 ms | 167 ms | – |
| TSFM-1-28M (26.9M) | Tiny | 0.775 | 0.577 | 81.4 ms | 52.7 ms | – |
| Simons-25M (25.1M) | Tiny | 0.779 | 0.592 | **47.9 ms** | **13.4 ms** | – |
| Holt-Winters | Classical | **1.029** | 0.919 | 18.8 ms | – | – |
| AutoTheta | Classical | 1.052 | **0.882** | **15.3 ms** | – | – |

* Median time of one forecast (history in, nine quantiles of the next 112 steps out, batch size 1, covariates for the models that use them). **CPU:** float32, 6
  threads; **GPU, plain PyTorch:** the model as its package ships it; **GPU, custom kernels:** Basin's Triton kernels replayed as CUDA graphs and
  the Triton kernels of the Chronos-3 package (on from torch 2.14). A dash: no such version, or (classical methods) CPU only.
* Basin-Tiny with its kernels takes **4.0 ms**: 3.4× faster than the fastest published model on this GPU
  (Simons-25M, 13.4 ms) and 6.8× faster than Chronos-3 tiny with its kernels (27.2 ms).
  The same PyTorch operations replayed from CUDA graphs, with no generated kernel (`graph`), take 4.4 ms. In plain eager PyTorch it takes 16.6 ms, 48% less than Timestral-28M and
  Chronos-3 tiny, and more than Simons-25M. Basin-Tiny runs in float32 (the precision of its scores); the previous Basin-Tiny ran bf16 and needed 1.4 ms.
* Basin-215M with its kernels takes **12.9 ms**, as fast as the fastest published model of its size (Simons-178M,
  13.8 ms) and 4 to 13× faster than the other models of its size (50.4 ms to 167 ms); in plain
  PyTorch it takes 21.5 ms.
* On a CPU Basin-Tiny takes 54.1 ms, second of the five Tiny models (Simons-25M 47.9 ms, Timestral-28M 68.5 ms, TSFM-1-28M 81.4 ms,
  Chronos-3 tiny 88.7 ms), and Basin-215M 213 ms with its CPU implementation `pytorch-split` (268 ms in plain PyTorch), level with Simons-178M (213 ms), the fastest of the Medium models. Chronos-3-base needs
  2.2 s. Holt-Winters (18.8 ms) and AutoTheta (15.3 ms) are the fastest of all on a CPU, and score worse than the naive forecast on NASA.

## How it was measured

The protocol is that of `src/15_basin_tiny/nasa_latency.py` and stage 14 (`src/20_latency_study/README.md` has all details and the decisions that were made):

* The 4,985 cases of the NASA benchmark (64 to 2,048 steps of history, 0 to 5 covariates). **One case is one call**: history (and, for the models that take them, the covariates, history only) in, the 9 x 112
  quantiles out as a numpy array; the timer covers the whole call (conversions, transfers, forward pass, post-processing, copy back); the GPU is synchronised before the timer starts and after the call; the first call of
  every input shape (33 of them) is made once more beforehand and not counted (three times for Basin-215M's `triton` and `custom`, whose package needs three requests to be in steady state).
* **GPU runs:** every case, except the variants and the four slowest default runs (Chronos-3-base with and without its kernels, TSFM-1-224M, TimeH2O-v1), which use 1,000 evenly spaced cases: the time of these models hardly depends on the length of the
  history. 4 torch threads, 40% of the GPU memory (never shared memory). **CPU runs:** an evenly spaced subset of the cases, as many as fit in about 10 to 15 minutes per model (cases per model in the table below; 6 torch threads, the six physical cores).
  Holt-Winters and AutoTheta run as in stage 14: one process, one thread, the target only.
* Every run over all 4,985 cases was also scored (22 runs): the nMASE of each equals the one in the README to within 0.005, so every model computes what it computes in the benchmark.
* The machine was otherwise idle (another job on it was paused for the study): the JSON of each run records the load of the host, the GPU load and clocks at start and end; none of the 50 runs started with a loaded host or GPU.
  The study ran one configuration at a time, 11:24 to 14:30 on 2026-12-28.
* Basin-Tiny (29.8M) was timed on 2027-01-01 (23:27 to 23:48, one configuration at a time, with nothing else of ours running), together with its fastest peer,
  Simons-25M, so that their ratio comes from one session. In that session Simons-25M, timed again beside Basin-Tiny, read 12.8 ms on the GPU and 44.2 ms on the CPU (-4% and -8% against 2026-12-28), so the machine ran faster (quieter) than on that morning; the tables keep the numbers of 2026-12-28 for every model except Basin-Tiny, which makes the comparison with them a little favourable for Basin-Tiny. Against the Simons-25M of its own session Basin-Tiny took 3.2x less time with its kernels, 2.9x less with its graph of plain operations, and 1.30x / 1.22x as long in eager PyTorch / on the CPU.
* Nothing was downloaded or uploaded: every model is loaded from the project's cache at its pinned revision.

## Every configuration that was run

`default` marks what the package does by itself; `option` is a variant it offers (or, for Chronos-3 under torch 2.12 and for TimeH2O, a switch of
its fast path that was forced). The nMASE checks and the cases per run are in the JSON files.

| Model | Device | Variant | torch | Cases | Median | Mean | 95th percentile | What |
|---|---|---|---|---:|---:|---:|---:|---|
| Basin-215M | CPU | `plain` (default) | 2.12.0 | 1,000 of 4,985 | 268 ms | 482 ms | 1.8 s | float32, 6 threads, even subset of the cases |
| Basin-215M | CPU | `split` (option) | 2.12.0 | 1,000 of 4,985 | 213 ms | 363 ms | 1.3 s | backend pytorch-split: large products on two thread teams (what load_model picks on a CPU with SMT) |
| Basin-215M | GPU | `plain` (default) | 2.12.0 | 4,985 | 21.5 ms | 27.4 ms | 66.4 ms | backend pytorch |
| Basin-215M | GPU | `custom` (default) | 2.12.0 | 4,985 | 12.9 ms | 18.5 ms | 58.7 ms | backend full: Triton kernels replayed from CUDA graphs (what load_model picks) |
| Basin-215M | GPU | `triton` (option) | 2.12.0 | 4,985 | 16.8 ms | 22.6 ms | 62.5 ms | backend triton: generated Triton kernels, launched one by one (no CUDA graphs) |
| Chronos-3-base | CPU | `plain` (default) | 2.12.0 | 250 of 4,985 | 2.2 s | 2.9 s | 8.1 s | float32, 6 threads, even subset of the cases |
| Chronos-3-base | GPU | `plain` (default) | 2.12.0 | 1,000 of 4,985 | 117 ms | 117 ms | 125 ms | package default under torch 2.12 (no fused path) |
| Chronos-3-base | GPU | `compile` (option) | 2.12.0 | 1,000 of 4,985 | 43.0 ms | 47.8 ms | 79.4 ms | torch 2.12 + Chronos3Pipeline.compile() (torch.compile of the encoder; one-row batches run eager) |
| Chronos-3-base | GPU | `custom` (default) | 2.14.1 | 1,000 of 4,985 | 96.3 ms | 96.3 ms | 101 ms | package default under torch 2.14: fused rms_norm + Triton qk_finish kernel |
| Chronos-3-base | GPU | `kernel_t212` (option) | 2.12.0 | 1,000 of 4,985 | 95.4 ms | 95.2 ms | 98.6 ms | torch 2.12 with layers._FUSED forced on: the kernel on, the torch version kept |
| Chronos-3-base | GPU | `plain_t214` (option) | 2.14.1 | 1,000 of 4,985 | 122 ms | 122 ms | 126 ms | torch 2.14 with CHRONOS3_FUSED=0: the kernel off, the torch version kept |
| Basin-Tiny | CPU | `plain` (default) | 2.12.0 | 4,985 | 54.1 ms | 82.9 ms | 266 ms | float32, 6 threads (the number of cases is in the cases column: all of them, or an even subset) |
| Basin-Tiny | GPU | `plain` (default) | 2.12.0 | 4,985 | 16.6 ms | 16.6 ms | 18.2 ms | backend pytorch |
| Basin-Tiny | GPU | `custom` (default) | 2.12.0 | 4,985 | 4.0 ms | 4.9 ms | 11.7 ms | backend full: Triton kernels replayed from CUDA graphs (what load_model picks) |
| Basin-Tiny | GPU | `graph` (option) | 2.12.0 | 4,985 | 4.4 ms | 5.4 ms | 12.5 ms | backend graph: the operations of plain PyTorch, replayed from CUDA graphs (no generated kernel) |
| Basin-Tiny | GPU | `triton` (option) | 2.12.0 | 4,985 | 10.3 ms | 10.8 ms | 14.8 ms | backend triton: generated Triton kernels, launched one by one (no CUDA graphs) |
| Basin-Tiny | CPU | `plain` (default) | 2.12.0 | 4,985 | 72.1 ms | 79.7 ms | 158 ms | float32, 6 threads, even subset of the cases |
| Basin-Tiny | CPU | `split` (option) | 2.12.0 | 4,985 | 69.8 ms | 77.4 ms | 140 ms | backend pytorch-split: large products on two thread teams (what load_model picks on a CPU with SMT) |
| Basin-Tiny | GPU | `plain` (default) | 2.12.0 | 4,985 | 19.9 ms | 32.0 ms | 59.0 ms | backend pytorch |
| Basin-Tiny | GPU | `custom` (default) | 2.12.0 | 4,985 | 1.4 ms | 1.5 ms | 2.2 ms | backend full: Triton kernels replayed from CUDA graphs (what load_model picks) |
| Basin-Tiny | GPU | `triton` (option) | 2.12.0 | 4,985 | 2.9 ms | 4.4 ms | 8.2 ms | backend triton: generated Triton kernels, launched one by one (no CUDA graphs) |
| Chronos-3-small | CPU | `plain` (default) | 2.12.0 | 600 of 4,985 | 582 ms | 809 ms | 2.4 s | float32, 6 threads, even subset of the cases |
| Chronos-3-small | GPU | `plain` (default) | 2.12.0 | 4,985 | 67.5 ms | 67.5 ms | 71.2 ms | package default under torch 2.12 (no fused path) |
| Chronos-3-small | GPU | `compile` (option) | 2.12.0 | 1,000 of 4,985 | 26.5 ms | 27.2 ms | 33.9 ms | torch 2.12 + Chronos3Pipeline.compile() (torch.compile of the encoder; one-row batches run eager) |
| Chronos-3-small | GPU | `custom` (default) | 2.14.1 | 4,985 | 56.1 ms | 56.1 ms | 59.5 ms | package default under torch 2.14: fused rms_norm + Triton qk_finish kernel |
| Chronos-3-small | GPU | `kernel_t212` (option) | 2.12.0 | 1,000 of 4,985 | 53.5 ms | 53.3 ms | 55.7 ms | torch 2.12 with layers._FUSED forced on: the kernel on, the torch version kept |
| Chronos-3-small | GPU | `plain_t214` (option) | 2.14.1 | 1,000 of 4,985 | 67.6 ms | 67.4 ms | 70.0 ms | torch 2.14 with CHRONOS3_FUSED=0: the kernel off, the torch version kept |
| Timestral-209M | CPU | `plain` (default) | 2.12.0 | 1,000 of 4,985 | 334 ms | 541 ms | 2.0 s | float32, 6 threads, even subset of the cases |
| Timestral-209M | GPU | `plain` (default) | 2.12.0 | 4,985 | 50.4 ms | 53.1 ms | 78.9 ms | package default: float32, no custom kernels found |
| Timestral-28M | CPU | `plain` (default) | 2.12.0 | 4,985 | 68.5 ms | 97.2 ms | 335 ms | float32, 6 threads, even subset of the cases |
| Timestral-28M | GPU | `plain` (default) | 2.12.0 | 4,985 | 31.7 ms | 31.8 ms | 34.0 ms | package default: float32, no custom kernels found |
| Chronos-3 tiny | CPU | `plain` (default) | 2.12.0 | 4,985 | 88.7 ms | 113 ms | 325 ms | float32, 6 threads, even subset of the cases |
| Chronos-3 tiny | GPU | `plain` (default) | 2.12.0 | 4,985 | 31.6 ms | 31.9 ms | 34.7 ms | package default under torch 2.12 (no fused path) |
| Chronos-3 tiny | GPU | `compile` (option) | 2.12.0 | 1,000 of 4,985 | 17.9 ms | 18.0 ms | 19.7 ms | torch 2.12 + Chronos3Pipeline.compile() (torch.compile of the encoder; one-row batches run eager) |
| Chronos-3 tiny | GPU | `custom` (default) | 2.14.1 | 4,985 | 27.2 ms | 27.4 ms | 29.7 ms | package default under torch 2.14: fused rms_norm + Triton qk_finish kernel |
| Chronos-3 tiny | GPU | `kernel_t212` (option) | 2.12.0 | 1,000 of 4,985 | 26.8 ms | 26.9 ms | 28.8 ms | torch 2.12 with layers._FUSED forced on: the kernel on, the torch version kept |
| Chronos-3 tiny | GPU | `plain_t214` (option) | 2.14.1 | 1,000 of 4,985 | 32.4 ms | 32.4 ms | 34.4 ms | torch 2.14 with CHRONOS3_FUSED=0: the kernel off, the torch version kept |
| Simons-178M | CPU | `plain` (default) | 2.12.0 | 1,500 of 4,985 | 213 ms | 327 ms | 1.1 s | float32, 6 threads, even subset of the cases |
| Simons-178M | GPU | `plain` (default) | 2.12.0 | 4,985 | 13.8 ms | 14.5 ms | 19.9 ms | package default: float32 weights, bf16 autocast trunk on a GPU |
| Simons-178M | GPU | `fp32` (option) | 2.12.0 | 1,000 of 4,985 | 14.0 ms | 17.8 ms | 43.8 ms | forecast(mixed=False): everything in float32 |
| TSFM-1-224M | CPU | `plain` (default) | 2.12.0 | 500 of 4,985 | 392 ms | 629 ms | 2.1 s | float32, 6 threads, even subset of the cases |
| TSFM-1-224M | GPU | `plain` (default) | 2.12.0 | 1,000 of 4,985 | 81.2 ms | 84.7 ms | 115 ms | package default: float32, mirror average |
| TSFM-1-224M | GPU | `bf16` (option) | 2.12.0 | 1,000 of 4,985 | 91.1 ms | 91.3 ms | 95.0 ms | package option dtype='bfloat16' (the manifest lists it as supported) |
| Simons-297M | CPU | `plain` (default) | 2.12.0 | 600 of 4,985 | 321 ms | 511 ms | 1.7 s | float32, 6 threads, even subset of the cases |
| Simons-297M | GPU | `plain` (default) | 2.12.0 | 4,985 | 14.7 ms | 16.1 ms | 25.5 ms | package default: float32 weights, bf16 autocast trunk on a GPU |
| Simons-297M | GPU | `fp32` (option) | 2.12.0 | 1,000 of 4,985 | 19.2 ms | 24.8 ms | 68.2 ms | forecast(mixed=False): everything in float32 |
| TimeH2O-v1 | CPU | `plain` (default) | 2.12.0 | 600 of 4,985 | 445 ms | 746 ms | 2.2 s | float32, 6 threads, even subset of the cases |
| TimeH2O-v1 | GPU | `plain` (default) | 2.12.0 | 1,000 of 4,985 | 167 ms | 170 ms | 191 ms | package default: float32; its own Triton refinement kernel is on by default on a GPU |
| TimeH2O-v1 | GPU | `no_kernel` (option) | 2.12.0 | 1,000 of 4,985 | 212 ms | 213 ms | 230 ms | the package's own Triton refinement kernel switched off (its fallback code runs) |
| TSFM-1-28M | CPU | `plain` (default) | 2.12.0 | 1,500 of 4,985 | 81.4 ms | 121 ms | 368 ms | float32, 6 threads, even subset of the cases |
| TSFM-1-28M | GPU | `plain` (default) | 2.12.0 | 4,985 | 52.7 ms | 53.0 ms | 55.5 ms | package default: float32, mirror average |
| TSFM-1-28M | GPU | `bf16` (option) | 2.12.0 | 1,000 of 4,985 | 57.2 ms | 57.4 ms | 59.6 ms | package option dtype='bfloat16' (the manifest lists it as supported) |
| Simons-25M | CPU | `plain` (default) | 2.12.0 | 4,985 | 47.9 ms | 67.9 ms | 219 ms | float32, 6 threads, even subset of the cases |
| Simons-25M | GPU | `plain` (default) | 2.12.0 | 4,985 | 13.4 ms | 13.6 ms | 14.8 ms | package default: float32 weights, bf16 autocast trunk on a GPU |
| Simons-25M | GPU | `fp32` (option) | 2.12.0 | 1,000 of 4,985 | 12.3 ms | 12.5 ms | 14.9 ms | forecast(mixed=False): everything in float32 |
| Holt-Winters | CPU | `plain` (default) | 2.12.0 | 4,985 | 18.8 ms | 39.5 ms | 123 ms | one process, target only (no covariates) |
| AutoTheta | CPU | `plain` (default) | 2.12.0 | 4,985 | 15.3 ms | 62.5 ms | 316 ms | one process, target only (no covariates) |

## Median per history length, GPU, default configurations

| Model | Variant | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| Basin-215M | `plain` | 18.9 ms | 19.3 ms | 20.8 ms | 25.7 ms | 35.9 ms | 58.7 ms |
| Basin-215M | `custom` | 9.8 ms | 10.1 ms | 11.1 ms | 18.5 ms | 28.7 ms | 51.6 ms |
| Chronos-3-base | `plain` | 117 ms | 117 ms | 117 ms | 117 ms | 117 ms | 117 ms |
| Chronos-3-base | `custom` | 96.0 ms | 96.1 ms | 95.8 ms | 96.5 ms | 96.1 ms | 96.9 ms |
| Basin-Tiny | `plain` | 15.5 ms | 16.1 ms | 16.7 ms | 16.7 ms | 16.7 ms | 17.3 ms |
| Basin-Tiny | `custom` | 3.1 ms | 3.3 ms | 3.7 ms | 4.4 ms | 6.8 ms | 11.1 ms |
| Basin-Tiny | `plain` | 57.0 ms | 57.6 ms | 19.4 ms | 19.4 ms | 19.5 ms | 19.5 ms |
| Basin-Tiny | `custom` | 2.0 ms | 2.0 ms | 1.0 ms | 1.1 ms | 1.3 ms | 2.0 ms |
| Chronos-3-small | `plain` | 67.5 ms | 67.3 ms | 67.5 ms | 67.5 ms | 67.6 ms | 67.7 ms |
| Chronos-3-small | `custom` | 55.8 ms | 56.0 ms | 56.0 ms | 56.1 ms | 56.3 ms | 56.3 ms |
| Timestral-209M | `plain` | 50.9 ms | 48.7 ms | 50.0 ms | 50.5 ms | 52.3 ms | 71.5 ms |
| Timestral-28M | `plain` | 31.4 ms | 30.5 ms | 31.5 ms | 31.8 ms | 32.2 ms | 32.4 ms |
| Chronos-3 tiny | `plain` | 31.7 ms | 31.6 ms | 31.6 ms | 31.7 ms | 31.7 ms | 31.5 ms |
| Chronos-3 tiny | `custom` | 27.0 ms | 27.2 ms | 27.3 ms | 27.3 ms | 27.4 ms | 27.1 ms |
| Simons-178M | `plain` | 13.6 ms | 13.4 ms | 13.7 ms | 13.8 ms | 14.9 ms | 18.8 ms |
| TSFM-1-224M | `plain` | 80.3 ms | 80.6 ms | 80.7 ms | 80.9 ms | 82.6 ms | 106 ms |
| Simons-297M | `plain` | 14.0 ms | 13.8 ms | 14.6 ms | 15.7 ms | 18.2 ms | 25.0 ms |
| TimeH2O-v1 | `plain` | 161 ms | 162 ms | 167 ms | 168 ms | 170 ms | 190 ms |
| TSFM-1-28M | `plain` | 52.8 ms | 52.5 ms | 52.7 ms | 52.8 ms | 52.8 ms | 52.6 ms |
| Simons-25M | `plain` | 13.4 ms | 13.2 ms | 13.4 ms | 13.4 ms | 13.4 ms | 13.4 ms |

The published models take about the same time at every length; Basin-Tiny needs three model calls for a history of 128 steps or fewer (the 2x
upsampled passes of its scoring recipe), and Basin-215M grows with the history from 512 steps on.

## What each package ships, and the precision it runs in on a GPU

| Model (package) | Custom kernels and fast paths found in the package | Precision on the GPU |
|---|---|---|
| Basin-Tiny (both versions), Basin-215M | own Triton kernels replayed as CUDA graphs (`full`, what `load_model` picks), the same kernels launched one by one (`triton`), plain PyTorch (`pytorch`); the new Basin-Tiny also `graph` (plain PyTorch operations replayed from CUDA graphs) | float32 (Basin-Tiny 29.8M, Basin-215M); the previous Basin-Tiny: bf16 in the linear layers on a GPU, float32 on a CPU |
| Chronos-3 tiny, small, base (`chronos-forecasting` 3.0.0) | a Triton kernel (`qk_finish`: RMS norm and rotary embedding of queries and keys in one pass) and a fused RMS norm, switched on by the package from torch 2.14; `Chronos3Pipeline.compile()` (`torch.compile`), off by default | encoder weights in **float16** (the checkpoint's own dtype), the rest float32 |
| Timestral-28M, 209M (`timestral` 1.0.0) | none | float32 |
| TSFM-1-28M, 224M (`predictai-tsfm` 1.0.0) | none; `bfloat16` is a supported option | float32, mirror average |
| Simons-25M, 178M, 297M (`simons-forecasting` 0.1.4) | none; `mixed=False` runs float32 | **bf16 autocast trunk** (the default on a GPU) |
| TimeH2O-v1 (`h2ofm` 0.43.1) | a Triton kernel for the sequential refinement step, on whenever the GPU has compute capability 8.0 or more | float32 |
| Holt-Winters, AutoTheta (`statsforecast`) | CPU only (numba) | float64 |

On a CPU every model runs float32. No package ships flash attention, CUDA graphs or a TF32 switch; they use PyTorch's `scaled_dot_product_attention`.

## Findings

**The previous Basin-Tiny and Basin-215M in plain PyTorch.** Over all 4,985 cases the two take 19.9 ms and 21.5 ms. The README used to give 22.5 ms for both: two measurements,
on different days, of two models that are both bound by the CPU launching their operations one by one. Timed in one process, alternately, on 600 NASA cases, Basin-Tiny took 20.91 ms and Basin-215M 22.41 ms (Basin-215M
8% slower per case, median of the ratios). One forecast of 256 steps with 3 covariates launches 1568 CUDA kernels for Basin-Tiny and 1546 for Basin-215M, which keep the GPU busy for 2.68 ms and 11.09 ms:
the launches, not the size of the model (7 times more parameters), set the time. By history length: up to 128 steps Basin-Tiny needs 60.7 ms (three model calls) against 20.9 ms for Basin-215M; from 513 steps on 20.4 ms against
41.6 ms, when the larger matrices of Basin-215M make it GPU-bound. Replaying a CUDA graph removes the launches: Basin-Tiny drops to 1.4 ms (the Triton kernels launched one by one: 2.9 ms), Basin-215M to
12.9 ms (16.8 ms).

**Chronos-3's kernels.** Forcing the fused path on under torch 2.12 gives 26.8 ms, 53.5 ms and 95.4 ms (tiny, small, base) against 31.6 ms, 67.5 ms and 117 ms
without it: 15%, 21% and 18% faster. Under torch 2.14 with the kernels off the times are those of torch 2.12 without them (32.4 ms, 67.6 ms, 122 ms), and with
them on, the package default there, 27.2 ms, 56.1 ms, 96.3 ms: the speed-up is the kernels', not the torch version's. `Chronos3Pipeline.compile()`, off by default, is faster
still: 17.9 ms, 26.5 ms and 43.0 ms (43%, 61% and 63% faster than plain), at the price of a compile of about 40, 110 and 170 seconds on the
first call (reported separately in the JSON; 1,000 cases each, nearly every case takes the compiled path).

**Other packages.** Simons runs a bf16 trunk by default; in float32 (`mixed=False`) it takes 12.3 ms, 14.0 ms and 19.2 ms (25M, 178M, 297M) against 13.4 ms, 13.8 ms
and 14.7 ms. TSFM-1 in bfloat16 is slower than in float32 (57.2 ms against 52.7 ms for 28M, 91.1 ms against 81.2 ms for 224M). TimeH2O-v1's own Triton kernel saves
21% (167 ms against 212 ms without it); it is still the slowest model on the GPU.

**Basin-Tiny (29.8M).** Over the 4,985 cases it takes 16.6 ms in eager PyTorch (the research code: 26.8 ms), 10.3 ms with the Triton kernels launched one by one, 4.4 ms when the operations of the plain
model are replayed from CUDA graphs and 4.0 ms with the Triton kernels in graphs, and 54.1 ms on the CPU (the research code: 67.0 ms). 64 to 72% of the GPU time of a graph is cuBLAS float32 matrix products, which must stay cuBLAS's for the bits to stay. Every forecast of every version
is the research code's in every raw bit. `src/21_basin_tiny_v2_kernels/FULL_LOG.md` has what was tried, and why ten times the speed of the fastest peer is not reachable with these bits.

## CPU: the previous Basin-Tiny and Basin-215M with and without a second thread team for the large matrix products

On a CPU 60 to 85% of a Basin forecast is matrix products, which MKL runs at about half of what the six cores can do. `cpu_split.py` (the `pytorch-split` implementation, picked by `load_model` on a CPU
where a timing at load shows a gain) cuts every large product in two and runs the halves on two thread teams of 6 (the second one on a helper thread), with the bits of plain PyTorch (each product shape is compared once with the whole product).
The runs below were made one after the other on 2026-12-28 (the morning study, then the evening), 6 threads, the NASA cases, one per call:

| Model | Configuration | Cases | Median | Mean | 95th percentile | 64 steps | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Basin-Tiny (previous version) | plain PyTorch, morning (the study) | 4,985 | 72.1 ms | 79.7 ms | 158 ms | 106 ms | 113 ms | 36.8 ms | 49.5 ms | 80.1 ms | 150 ms |
| Basin-Tiny (previous version) | plain PyTorch, evening, before | 4,985 | 75.0 ms | 84.4 ms | 171 ms | 115 ms | 118 ms | 38.9 ms | 52.9 ms | 83.9 ms | 156 ms |
| Basin-Tiny (previous version) | `pytorch-split`, products >= 200 MFLOP of every history | 4,985 | 74.3 ms | 81.3 ms | 149 ms | 115 ms | 121 ms | 39.9 ms | 55.7 ms | 78.9 ms | 125 ms |
| Basin-Tiny (previous version) | `pytorch-split`, products >= 500 MFLOP of every history | 4,985 | 76.7 ms | 85.8 ms | 158 ms | 115 ms | 123 ms | 40.6 ms | 54.6 ms | 85.2 ms | 141 ms |
| Basin-Tiny (previous version) | `pytorch-split` as released (products >= 200 MFLOP of histories of 1,024 steps or more) | 4,985 | 69.8 ms | 77.4 ms | 140 ms | 111 ms | 115 ms | 37.9 ms | 51.6 ms | 74.6 ms | 121 ms |
| Basin-Tiny (previous version) | plain PyTorch, evening, after | 4,985 | 72.9 ms | 81.9 ms | 165 ms | 108 ms | 115 ms | 37.5 ms | 51.6 ms | 82.7 ms | 157 ms |
| Basin-Tiny (29.8M) | plain PyTorch (`pytorch`, what `load_model` picks), 2027-01-01 | 4,985 | 54.1 ms | 82.9 ms | 266 ms | 37.9 ms | 39.1 ms | 49.0 ms | 72.1 ms | 128 ms | 249 ms |
| Basin-215M | plain PyTorch, morning (the study) | 1,000 | 268 ms | 482 ms | 1.8 s | 195 ms | 190 ms | 256 ms | 400 ms | 820 ms | 1.6 s |
| Basin-215M | plain PyTorch, evening | 1,000 | 272 ms | 494 ms | 1.8 s | 199 ms | 192 ms | 262 ms | 412 ms | 836 ms | 1.6 s |
| Basin-215M | `pytorch-split` as released (products >= 100 MFLOP) | 1,000 | 213 ms | 363 ms | 1.3 s | 147 ms | 158 ms | 189 ms | 312 ms | 607 ms | 1.1 s |

Basin-215M gains 18 to 29% at every history length (22% at the median). The previous Basin-Tiny's products are smaller: the three plain runs differ by up to 4% among themselves (the drift of the machine), and the split, which the released
Basin-Tiny uses for histories of 1,024 steps or more only, lowers the median by 3 to 7%, the 95th percentile by 11 to 18%, 1,024 steps by 7 to 11% and 2,048 steps by about 20% (10 to 18% on native Windows); shorter histories are the same as plain PyTorch within the drift.
The README therefore shows the previous Basin-Tiny's plain number and Basin-215M's split number (the split is shown only where it moves the median by more than 5%). On native Windows (torch 2.12.0+cpu, the same CPU) the split
gave Basin-215M 166 and 180 ms against 232 and 227 ms on 40 requests, with identical bits. The thread count of the process decides the last bits of a CPU forecast (the research code's too), so using more threads for the whole forward is not an exact way to go faster
(`src/19_basin_215m_kernels/FULL_LOG.md`, section "CPU"). The new Basin-Tiny (29.8M) has still smaller products (a few hundred rows of 384 columns); the split of products with at least 512 rows made its median 3% slower and its longest histories 3% faster, so it has no split implementation (`src/21_basin_tiny_v2_kernels/FULL_LOG.md`, section 4).

## Compared with the numbers the README had before

The earlier numbers were measured between 2026-12-18 and 2026-12-27 by two different harnesses, on different days, partly while other jobs ran on the machine. Today's come from one harness on an idle machine and
differ by -13% to +8%:

| | before | now |
|---|---:|---:|
| Basin-Tiny (29.8M; the README gave the research code's times, kernels pending), plain / custom kernels / CPU | 26.8 / – / 67.0 ms | 16.6 ms / 4.0 ms / 54.1 ms |
| Basin-Tiny (previous version, 29.6M), plain / custom kernels / CPU | 22.5 / 1.3 / 70.9 ms | 19.9 ms / 1.4 ms / 72.1 ms |
| Basin-215M, plain / custom kernels / CPU (plain, split) | 22.5 / 13.0 / 254 ms | 21.5 ms / 12.9 ms / 268 ms, 213 ms |
| Timestral-28M | 35.6 ms | 31.7 ms |
| Chronos-3 tiny, plain / Triton kernels | 36.4 / 25.2 ms | 31.6 ms / 27.2 ms |
| TSFM-1-28M | 59.3 ms | 52.7 ms |
| Simons-25M | 15.2 ms | 13.4 ms |
| Holt-Winters, AutoTheta (CPU) | 20.1, 16.4 ms | 18.8 ms, 15.3 ms |

The previous Basin-Tiny's code timed here is the exact-only one of 2026-12-28 (`BASIN_TINY_FULL_LATENCY.md`); an A/B of it against the previous commit, three interleaved pairs of runs on the 120-request set, gave 1.43 ms (this code)
and 1.44 ms (the previous one), so the 1.4 ms (before: 1.3 ms) is the machine of today, not the code.

## Caveats

* One machine, one run per configuration, nothing repeated: a difference of a few percent between two configurations is within what a run-to-run difference on this machine can be (the previous Basin-Tiny with its kernels:
  1.39 ms in the study, 1.30 ms on 2026-12-19 with the previous code, 1.43 ms in the A/B).
* The plain-PyTorch numbers are bound by how fast the CPU issues GPU work (WSL2 under Windows on this desktop); on a slower CPU they are higher (the rented RTX 5090 machine took 26.1 ms for Basin-215M in plain PyTorch against 22.0 ms on this desktop,
  although its GPU is far stronger; see `BASIN_215M_FULL_LATENCY.md`), while the replay of a CUDA graph is GPU-bound.
* CPU timings drift by a few percent between runs on this machine (the previous Basin-Tiny in plain PyTorch: 72.1 ms in the morning, 75.0 and the same code again 1.5 hours later); the CPU medians are over evenly spaced subsets (250 to 1,500 cases for the slower models, see the table above); a median of 250 to 600 cases carries an error of a few percent. The GPU medians of the four slowest default
  runs and of all variants are over 1,000 cases.
* The previous Basin-Tiny's kernels were written on this GPU; on other GPU types some or all request shapes run recorded plain PyTorch (2.8 ms on an RTX 4090, 1.0 ms on an RTX 5090), see `BASIN_TINY_FULL_LATENCY.md`.
* The Chronos-3 "custom" numbers are from torch 2.14.1 and Triton 3.8.0, every other number from torch 2.12.0 and Triton 3.7.0.

## Reproduce

```bash
# in WSL2 on the machine, with nothing else running
bash src/20_latency_study/run_all.sh --dry-run               # the 50 configurations
LIMITS="chronos3_base__gpu_plain=1000,chronos3_base__gpu_custom=1000,tsfm1_224m__gpu_plain=1000,timeh2o_v1__gpu_plain=1000" bash src/20_latency_study/run_all.sh
python src/20_latency_study/report_tables.py readme          # the table of the README; `all` and `lengths` print the other tables of this document
```
