# Basin-215M custom latency (Triton kernels and CUDA graph replay) and the one-model release

**Date:** 2026-12-28 · **Branch:** `perf/basin-215m-kernel-optimization` · **Code:** `src/19_basin_215m_kernels/` (`basin_215m.py` is the entry point;
`basin_215m_pytorch.py`, `basin_215m_triton.py`, `basin_215m_full.py` are the three implementations it chooses from) ·
**Model:** `basin_215m_v9_grand/best_head.pt` (214.7M parameters, float32)

## Summary

Basin-215M ships as one model with three implementations of the same forecast, and a check at load time picks the fastest one the machine can run. All three give the
same forecasts, **bit for bit**, as plain PyTorch on the device they run on; on each of the three GPUs tested (RTX 5070, RTX 4090, RTX 5090) and on the CPU these are also
the very forecasts of the research code (the code the reported benchmark scores come from). The fast implementations only change how the work is launched and fused; they never change the arithmetic.

| Median time of one forecast (history in, quantiles out, batch size 1) | Research code | Plain PyTorch | Triton kernels | Triton kernels + CUDA graphs |
|---|---:|---:|---:|---:|
| RTX 5070 (WSL2), 4,985 NASA cases | – | 22.5 ms | 17.0 ms | **13.0 ms** |
| RTX 5070 (WSL2), 250 random NASA cases | 31.9 ms | 22.0 ms | 16.5 ms | **12.8 ms** |
| RTX 4090 (rented, RunPod), 250 random NASA cases | 33.2 ms | 22.2 ms | 13.6 ms | **5.7 ms** |
| RTX 5090 (rented, RunPod), 250 random NASA cases | 39.7 ms | 26.1 ms | 16.1 ms | **6.2 ms** |
| CPU only (Ryzen 5 7600X3D, 6 threads), 120 requests | – | 254 ms | – | – |

Timed again on 2026-12-28 by the script of `src/20_latency_study` (all 4,985 cases, an idle machine): 21.5 ms in plain PyTorch, 16.8 ms with the Triton kernels, 12.9 ms with the graphs, 268 ms on the CPU in plain PyTorch (1,000 evenly spaced cases; 272 ms that evening) and 213 ms on the CPU with the `pytorch-split` implementation (see "On a CPU" below); see [LATENCY_COMPARISON.md](LATENCY_COMPARISON.md).

On the 120 real requests of the protocol used for the earlier stages (`bench_latency.py`, histories of 64 to 2,048 steps, 0 to 5 covariates), RTX 5070, nothing else running:
plain PyTorch 22.3 ms, Triton kernels 16.0 ms, Triton kernels + CUDA graphs **10.9 ms** (two runs: 10.91 and 10.85 ms); paired and interleaved against plain PyTorch the graph version
takes **0.520** of its time (10 passes, 0.509 to 0.530). By history length (median, ms):

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| Plain PyTorch | 20.2 | 20.9 | 21.6 | 22.3 | 28.1 | 49.0 |
| Triton kernels | 13.1 | 13.8 | 14.7 | 17.1 | 24.0 | 44.8 |
| **Triton kernels + CUDA graphs** | **7.2** | **7.6** | **10.1** | **13.2** | **20.2** | **41.4** |

The rented machines have slower CPUs than the desktop (AMD EPYC 7513 and 7543 against a Ryzen 5 7600X3D); the plain PyTorch and Triton versions are limited by how fast the CPU
issues kernel launches (about 1,640 and 850 per forecast), so their times follow the CPU more than the GPU. The graph version issues one launch and is limited by the GPU.

## How the implementations differ

| Implementation | What it does | Needs |
|---|---|---|
| `pytorch` | plain PyTorch operations: the formulation of the research code with the launches trimmed (about 1,640 kernels per forecast) | any device |
| `triton` | records the ATen operations of one forward per request shape, fuses the element-wise work around the matrix products, sums and attention into generated Triton kernels (about 850 launches per forecast) and replays the rest as straight-line Python | NVIDIA GPU, Linux or WSL2 |
| `full` | the plan of `triton`, recorded once per request shape as a CUDA graph together with the upload of the history, the mirror combination and the download of the result, replayed with one call | the same |
| `pytorch-split` | `pytorch` on a CPU, with every large float32 matrix product cut in two and run by two thread teams (`cpu_split.py`); the same bits | a CPU with two hardware threads per core |

What stays identical: the float32 matrix products are PyTorch's own cuBLAS calls (a Triton GEMM that matches cuBLAS's bits was found impossible: it matched for some shapes only and
was 1.5 to 2.3 times slower), as are the sums, scans, softmax, normalisations and attention; the generated kernels reproduce the rounding of the PyTorch operations they replace
(same formulas, IEEE division and square root, libdevice `exp`/`log`/`rsqrt`, no fused multiply-add). Every new request shape is checked bit for bit against the plain-PyTorch
forward before its plan is used (a shape whose fused plan differs is replayed without fusion, and one whose replay differs runs plain PyTorch), and the first replay of every graph
is compared with the eager run of the same request.

## What bounds the speed

A graph replays the kernels back to back, so the time of a forecast is the GPU time of its kernels. On the RTX 5070 the cuBLAS matrix products take 68 to 75% of it and the attention 8 to 10% (200 to 250 cuBLAS kernel launches
per forecast, at about 10 of the card's 31 TFLOP/s: the matrices are small, 16 to 2,048 rows against 896 to 5,120 columns, and with few rows they are limited by reading the
860 MB of weights), the generated kernels 7 to 9%, the normalisations, sums and other small kernels 8 to 15%. The host adds 0.04 to 0.2 ms per request (filling the input, one launch, waiting, the guard). Running independent work on a second stream inside the graph
(the gate projection of each attention beside the attention, or the head's history-only features beside the layers) did not help: every fork and join cost about 35 us, and the
second variant only looked faster because it raced (head operations read tensors of the main stream), so neither is used. The one large lever left, TF32 or bf16 matrix products,
changes the third and fourth digit of the forecasts, so it is not taken. Details and the measurements of each step are in `src/19_basin_215m_kernels/FULL_LOG.md` and `TRITON_LOG.md`.

## Start-up on a new machine

`cold_start.py` runs the release folder in a fresh process outside the repository, once with empty kernel caches and once with the caches the first run left:

| Machine | First start on the machine: ready after | Every later start | First, second, third request of a history length |
|---|---:|---:|---|
| RTX 4090 (EPYC 7513) | 23 s | 8.7 s | 33 ms (plain PyTorch) / 0.49 s (plan and graph) / 6.3 ms |
| RTX 5090 (EPYC 7543) | 37 s | 19 s | 33 ms / 0.43 s / 6.5 ms |
| RTX 5070 (WSL2) | 72 s | 9.1 s | 30 ms (plain PyTorch) / 0.35 s (plan and graph) / 13.2 ms |

The start includes loading the 819 MiB of weights, building the plain-PyTorch reference, six synthetic requests through the chosen implementation (four calls each) and a bit-for-bit
comparison with the reference. The 137 generated kernels are compiled once per machine (21 MiB of Triton cache). A recorded graph holds 2 to 4 MB of GPU memory; 64 history
lengths are kept, then all are dropped together.

## On other GPU types: rented RTX 4090 and RTX 5090

`cross_gpu_check.py` (2026-12-27) forecasts 250 random NASA cases on each machine with the research code and with each implementation of the release folder, at the same torch (2.12.0+cu130) and
Triton (3.7.0) as the RTX 5070: RunPod secure cloud, RTX 4090 in EUR-IS-2 (driver 595.112.13, compute capability 8.9) and RTX 5090 in EUR-NO-1 (driver 595.112.13, 12.0).

| | RTX 4090 | RTX 5090 |
|---|---|---|
| Each implementation against the research code on the same GPU | 250 / 250 identical, bit for bit (`pytorch`, `triton`, `full`) | 250 / 250 identical (all three) |
| Version chosen by `load_model` | `full`, its load-time check passed | `full`, passed |
| Plans / graphs | 31 fused plans, 31 graphs, 0 fallbacks | 31 / 31 / 0 |
| Median time of one forecast, plain PyTorch / Triton / Triton + graphs (research code) | 22.2 / 13.6 / 5.7 ms (33.2 ms) | 26.1 / 16.1 / 6.2 ms (39.7 ms) |
| Host CPU | AMD EPYC 7513 (12 vCPUs) | AMD EPYC 7543 (15 vCPUs) |
| Forecasts against the RTX 5070's (the same for each implementation) | 3 / 250 identical; difference of a value in units of the history's standard deviation: median 0, 99th percentile 1.9e-5, largest 3.9e-3 | 10 / 250 identical; median 0, 99th percentile 2.3e-6, largest 4.3e-4 |
| Scores of the 250 cases (benchmark nMASE / nCRPS, 14 datasets) | 0.53170 / 0.44702, the same to five digits as on the RTX 5070; a case's MASE changes by a median 0.000% (largest 0.01%) | 0.53170 / 0.44702; median 0.000% (largest 0.00%) |

The release folder the two rented machines ran differs from the final release folder only in comments, docstrings and formatting (the seven code files compared by syntax tree).

Unlike Basin-Tiny, whose kernels copy the order of PyTorch's sums on the RTX 5070 and so are used on another GPU type only for the request shapes where a check shows plain PyTorch's bits (the others run plain PyTorch recorded as a CUDA graph), Basin-215M's fast implementations do not depend on the
GPU: its matrix products and sums are PyTorch's own calls on that GPU. A GPU type rounds differently from another (plain PyTorch included), so the forecasts of one GPU type differ
slightly from those of another; each GPU type reproduces itself.

## On a CPU: plain PyTorch, and a second thread team for the large products

On a CPU Basin-215M runs plain PyTorch in float32: 262 ms median on the 120 requests of `bench_latency.py`, 272 ms on 1,000 NASA cases (Ryzen 5 7600X3D, WSL2, 6 threads).
`aten::mm` is 84% of that time, running at about half of what the cores can do (400 to 450 GFLOP/s; with 12 threads MKL gets 700 to 760). The thread count of the process
cannot be raised for the whole forward, because it decides the last bits of a CPU forecast (the research code's too: `silu`, `sigmoid` and `softmax` are cut into one chunk
per thread, and the vectorised body and the scalar tail of a chunk round differently; with 1, 2, 3, 4 and 12 threads only 2, 22, 11, 16 and 22 of 40 forecasts equal the
6-thread ones, and the module equals the research code at 1, 6 and 12 threads). The bits of MKL's products themselves do not depend on the thread count, so
`cpu_split.py` cuts every product of 100 MFLOP or more in two (at a multiple of 64 rows or columns) and runs the halves on two teams of 6 threads, one on the calling
thread and one on a helper thread. Each product shape is compared once with the whole product and split only if the bits are equal, `load_model` times the split first
(at least 1.15 times faster, else plain PyTorch), and `BASIN_CPU_SPLIT=0` turns it off.

| 1,000 NASA cases, 6 threads | Median | Mean | 95th percentile | 64 steps | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain PyTorch | 272.3 ms | 493.9 | 1,835 | 199.5 | 191.7 | 262.2 | 411.9 | 835.5 | 1,578.6 |
| `pytorch-split` | **213.1 ms** | 362.5 | 1,328 | 147.3 | 157.8 | 189.0 | 312.4 | 606.9 | 1,117.1 |

22% less at the median, 27% on the mean, 18 to 29% at every history length. Not exact and therefore not used: 12 threads for the process (198 ms against 231 ms on 40 requests, other bits),
bf16 on the CPU (32% faster, forecasts 0.75% of the history's standard deviation off at the median per request and up to 7.8%), oneDNN products (not faster, 90% of the elements differ in the
last bit), switching the thread count around each product (bit-identical, 5.5 times slower). The other things that were measured are in `src/19_basin_215m_kernels/FULL_LOG.md`, section
"CPU". Basin-Tiny's products are smaller and the split gives it nothing at the median (`BASIN_TINY_FULL_LATENCY.md`).

## Verification: the forecasts do not change

| Check | What | Result |
|---|---|---|
| `tape_check.py` | the 260 parity requests (every history length, covariate count, gaps, constants, huge and tiny scales), three calls each, so that the third replays the graph | 260 of 260 identical (73 request shapes, all with fused plans, 92 graphs recorded, none rejected) |
| `edge_cases.py --repeat 3` | 1- and 2-step histories, all NaN, infinities, constants, over-length histories, float64 and strided input | all identical (graph module and entry point) |
| `fuzz.py --repeat 3` | random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, batches, masks) against the research code | 300 of 300 and 150 of 150 single requests identical (graph module); 150 of 150 (entry point) |
| `parity.py --device cpu` | entry point on a CPU (plain PyTorch) | 260 of 260 and 64 of 64 batched identical |
| `full_eval.py --repeat 3` through `basin_215m.py` | every forecast of the benchmark sets, the research code against the entry point (the third call of each request is a graph replay), raw bits and scores | **NASA 4,985 of 4,985**, **operational 4,330 of 4,330**, **validation 3,991 of 3,991 identical**; nMASE / nCRPS 0.712782 / 0.632957, 0.542489 / 0.463087 and 0.541890 / 0.470757 from both |
| CPU: `parity.py --batched`, `edge_cases.py --repeat 2`, `fuzz.py --repeat 2`, `full_eval.py --repeat 3` through `basin_215m.py` (implementation `pytorch-split`, 6 threads) | 260 parity requests and 64 batched calls, edge cases, 120 fuzz requests, 40 NASA and 40 operational cases against the live research code (three calls each) | **260 of 260, 64 of 64, all identical, 120 of 120, 80 of 80 identical in every raw bit**; `cpu_split_test.py` (300 random product shapes) passes; at 1 and 12 threads the module equals the research code (12 NASA cases each) |
| `cross_gpu_check.py` | 250 random NASA cases on a rented RTX 4090 and a rented RTX 5090 (and on the RTX 5070), the research code against each implementation of the release folder | 250 of 250 identical for each implementation on each of the three GPUs |

Run-time checks that stay on in the shipped model: the load-time check (six synthetic requests, four calls each, against a plain-PyTorch model that shares the weights), the check of every new request shape
(two inputs, bit for bit, against the plain-PyTorch forward) and the check of the first replay of every graph. What each implementation does on a machine where a check fails is to hand over to the next one
(`full` -> `triton` -> `pytorch`), never to return a different forecast.

## Reproducing

```bash
python src/19_basin_215m_kernels/make_release.py                       # results/basin_215m_release/basin-215m (819 MiB, 291 tensors verified against the checkpoint)
python src/19_basin_215m_kernels/cross_gpu_check.py cases              # 250 NASA cases
python src/19_basin_215m_kernels/cross_gpu_check.py check --release results/basin_215m_release/basin-215m --save forecasts.npz --report report.json   # on each GPU
python src/19_basin_215m_kernels/cold_start.py                         # start-up with empty kernel caches, then with the caches filled
python src/16_basin_tiny_kernels/cpu_split_test.py                      # the CPU split (cpu_split.py is the same file in both folders)
python src/19_basin_215m_kernels/parity.py --device cpu --threads 6 --batched --module src/19_basin_215m_kernels/basin_215m.py
python src/19_basin_215m_kernels/bench_latency.py --module src/19_basin_215m_kernels/basin_215m_full.py --ref-module src/19_basin_215m_kernels/basin_215m_pytorch.py
```
