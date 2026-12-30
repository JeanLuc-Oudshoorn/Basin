# Basin-Tiny full custom latency (CUDA graph replay)

**Date:** 2026-12-18 · **Branch:** `perf/basin-tiny-kernel-optimization` · **Code:** `src/16_basin_tiny_kernels/basin_tiny_full.py` ·
**Model:** `bn_v13_v11a_safeq_head` (29.62M parameters)

## Summary

One forecast of the full custom version of Basin-Tiny (history in, 9 quantiles of the next 112 steps out, numpy in and numpy out) takes a median of **1.47 ms on the GPU**
over the 120 real requests of the protocol: 2.3 times faster than the Triton version (3.41 ms), 15 times faster than the pure PyTorch version (21.66 ms) and about
23 times faster than the research code the work started from (33.4 ms). The forecasts are **bit for bit the same** as the research code's.

| | GPU (RTX 5070, WSL2, bf16) |
|---|---|
| Median latency per forecast, research code (start of the project) | 33.4 ms |
| Median, pure PyTorch version | 21.66 ms |
| Median, Triton version | 3.41 ms |
| Median, **full custom version** | **1.47 ms** |
| Mean, pure PyTorch → Triton → full custom | 35.2 → 5.1 → 1.55 ms |
| 95th percentile, pure PyTorch → Triton → full custom | 64.7 → 10.1 → 2.26 ms |
| Fastest request | 0.93 ms |
| Paired median ratio full custom / Triton, full custom / pure PyTorch | 0.343, 0.048 |

### Per history length (median, ms)

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pure PyTorch | 61.6 | 62.3 | 20.8 | 21.1 | 21.0 | 21.1 |
| Triton | 8.6 | 8.7 | 2.8 | 2.9 | 3.0 | 3.4 |
| **Full custom** | **1.9** | **2.0** | **1.0** | **1.1** | **1.2** | **1.8** |

A history of 128 steps or fewer takes three model calls (the 2x upsampled passes of the scoring recipe), the others one. Fixed single-request probes (`bench_latency.py --fixed`): 128 steps 2.06 ms, 256 steps 0.97 ms, 1,024 steps 1.28 ms.

## What makes it fast

The Triton version was launch-bound: about 200 kernels per forecast, launched from Python, 2.45 ms of CPU time for 1.04 ms of GPU time. The full custom version records a request once per
shape as a CUDA graph and replays it with one call; four further steps made the replay itself and the host's part shorter. Measured step by step against the Triton version (paired, 120 requests):

| Step | What | Median |
|---|---|---|
| Triton version | 200 launches from Python | 3.37 ms |
| 1 | the whole request (upload, every kernel, end of the request, download) as one graph; the part of the copy/trend head that needs the history only runs beside the 12 layers; the first of the three calls of a short history runs beside the other two | 1.88 ms |
| 2 | the history is read from, and the result written to, page-locked host memory by kernels: no transfer of the copy engine in the graph (on WSL2 each hand-over between the copy engine and the compute engine costs 50 to 100 us) | 1.78 ms |
| 3 | the head forks after the embedding and is recorded after the layers (the graph dispatches what was recorded first first, and a memset inside the embedding's cuBLAS call waited 330 us behind the head's kernels for 1,024-step requests) | 1.49 ms |
| 4 | the host forms the bounds of the guard (25 us of numpy) while the GPU runs instead of after it, and clamps from the page-locked buffer without a copy | 1.47 ms (-1.3%) |
| 5 | the features stage: the second float64 kernel over several programs per row (13 to 25 us -> 2.5 to 10 us), the first with a block that fits the series (5.9 -> 1.6 to 3.7 us) | 1.46 ms (-1.7%) |

For a three-call request of 64 steps the two kinds of concurrency are worth 3,016 us (everything in sequence) → 2,547 us (head beside the layers) → 1,790 us (first call beside the others) of GPU time per replay.

## Where the time goes now

A 256-step request with three covariates replays in about 865 us of GPU time (199 kernels; the GPU's clock runs 4 to 5% slower than the host's, so about 900 us of wall time): features of the history about 50 us (float64 statistics, a float64 `asinh` of 18 us),
embedding MLPs 43 us, the 12 blocks about 750 us (the out-projection + residual + norm kernel 18 x 15 us is the biggest item, then attention 18 x 5.7, the projections 6 to 8 each), the tail
(final norm, decode, mixer, mix) 75 us; the host adds about 80 us (graph launch 20, 12 us until the first kernel starts, 15 us from the end to the return of the wait; the guard in numpy runs under the GPU). Long histories (2,048 steps) are bound by the throughput of the matrix kernels (about 70% of the peak
of `mma.sync`). Details, platform measurements and the experiments that did not help are in `src/16_basin_tiny_kernels/FULL_LOG.md`.

## Verification: the forecasts do not change

| Check | What | Result |
|---|---|---|
| `full_eval.py` | every NASA forecast (4,985) and every validation forecast (3,058), research code against the full custom version, one request at a time | 4,985 of 4,985 and 3,058 of 3,058 identical (nMASE 0.744815, nCRPS 0.667172 from both) |
| `full_eval.py --repeat 3 --module basin_tiny.py` (2026-12-28, exact-only code), every one of the 3 calls of a request compared (the first records the graph, the others replay it) | every NASA (4,985), operational (4,330) and validation (3,058) forecast, research code against the released model, in three modes: the kernels as shipped, every request shape forced onto the recorded plain-PyTorch forward (`BASIN_TINY_FORCE_PURE=all`), a third of the shapes forced (`some`) | **identical in every raw bit in all three modes, in all 12,373 cases**; nMASE / nCRPS from both: NASA 0.744815 / 0.667172, operational 0.557269 / 0.480311, validation 0.537262 / 0.487148 |
| `parity.py --batched`, `edge_cases.py`, `fuzz.py --n 300` through `basin_tiny.py`, in the same three modes | 260 requests and 64 batched calls, the edge cases, 300 random requests | all identical in every mode |
| `modes_test.py` | shapes forced onto plain PyTorch, one flipped last bit in the kernels' output (must be found by the shape check), a forecast one bit off and one that does not repeat itself (must fail the start-up check) | all passed on the RTX 5070, the RTX 4090 and the RTX 5090 |
| `parity.py --batched` | 260 requests and 64 batched calls against stored outputs of the research code | 260 of 260 and 64 of 64 identical |
| `fuzz.py` | whole-model random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, batches, masks) | 3,000 of 3,000 identical on the final commit (seeds 401 to 405; 2,000 more on earlier commits) |
| request sequences of `fuzz.py` replayed with a loop that stops at the first CUDA error | graphs captured, replayed and dropped (about 200 graphs dropped per sequence) | 4 sequences of 500 requests with 192 graphs dropped each: no CUDA error (also with the default allocator) |
| `edge_cases.py` | float64 and strided arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the maximum length | all identical |
| `full_unit.py` | the guard split in two against `guard_np` (4,000 cases); the features stage against that of the Triton module (33 contexts); replays after the buffers of other shapes were freed and the free GPU memory overwritten with NaN; eager requests between replays; graphs dropped and rebuilt; the path without zero copy | all identical |
| capture | the first replay of every graph is compared with the eager run of the same request (a graph that differs is dropped) | built in |

## As released: one model that picks its implementation

Users get one entry point, `basin_tiny.py` (`load_model(path)`, `model.forecast(context, covariates)`), which runs this
graph version on an NVIDIA GPU under Linux / WSL2 and otherwise the Triton or the plain-PyTorch version. At load time it
forecasts six synthetic requests with the chosen version and with the plain-PyTorch pipeline and requires the same bits,
on every GPU (else it moves on to the next version; see [below](#on-other-gpu-types-exact-on-every-gpu-rented-rtx-4090-and-rtx-5090) for GPU types the kernels were not written on). Measured on 2026-12-19 (RTX 5070, WSL2):

| | torch 2.12.0 (Triton 3.7) | torch 2.14.1 (Triton 3.8) |
|---|---|---|
| Version chosen, load-time check | `full`, passed | `full`, passed |
| `full_eval.py --module basin_tiny.py`: research code against the released model, every case | NASA 4,985 / 4,985, validation 3,058 / 3,058 identical | NASA 4,985 / 4,985, validation 3,058 / 3,058 identical |
| `edge_cases.py`, `fuzz.py` (200 requests), against the research code | all identical | all identical |
| `parity.py` (260 requests) against outputs stored from the research code under torch 2.12 | 260 / 260 identical | differ: the research code itself rounds differently under torch 2.14 (its NASA nMASE 0.744815 → 0.744847) |
| Median time of one forecast, NASA (4,985 cases) | 1.30 ms | 1.39 ms |

So the released model reproduces the research code bit for bit under both torch versions; a newer torch changes the research
code's own last bits, and the released model follows it.

Start-up (`cold_start.py`, fresh processes; "ready" = from `import` to a loaded, checked model):

| | Ready | First request of a new history length | Later requests |
|---|---:|---:|---:|
| First start on a machine (Triton compiles the kernels) | 32–51 s | median 140 ms, up to 2.5 s | 1.3 ms |
| Every later start (Triton keeps the compiled kernels on disk, about 47 MiB) | 4.5–4.9 s | median 62–68 ms, up to 0.17 s | 1.3 ms |

The CUDA graphs cannot be shipped: a graph holds addresses in the memory of the process that recorded it, so it is
recorded on the first request of each shape (`model.warmup(lengths, covariates)` does that up front). The range of the
first start comes from three runs (51 s while a package install ran beside it). Shipping the compiled kernels was tried
and works (first start 11.7 s), but they only fit one GPU architecture and Triton version, so the release does not carry
them.

### On other GPU types: exact on every GPU, rented RTX 4090 and RTX 5090

Since 2026-12-28 Basin-Tiny has **no tolerance**: on every GPU its forecasts are the very bits of plain PyTorch on that GPU,
which are the research code's. The Triton kernels copy the order in which cuBLAS and PyTorch's reductions add up on the RTX
5070 (sm120); another GPU type adds up in another order, and plain PyTorch itself gives other bits there. So every request shape
(batch, variates, patches, variate mask) is checked once, in the first request that has it: the Triton forward has to give the
bits of the plain PyTorch forward for two synthetic series of that shape on this GPU. A shape for which it does not runs the
plain PyTorch forward instead, and `basin_tiny_full.py` records that forward as a CUDA graph like any other (the first replay is
compared with the eager run). A graph of plain PyTorch calls replays the very kernels PyTorch launches, so it cannot change a bit.
On the RTX 5070 it takes about 3 ms for a history of more than 128 steps and 8 ms for a shorter one (three model calls), against 1 to 2 ms
for the kernels and 19 and 55 ms for launching the operations one by one. `model.shape_modes` counts the shapes of each kind and
`model.model.rejected_shapes` lists the shapes on which the kernels failed the check.

`cross_gpu_check.py` (2026-12-28): 250 random cases of the NASA benchmark and 250 of the operational benchmark (4,330 cases, 16
datasets) forecast on the RTX 5070 and on rented secure-cloud machines (RunPod; torch 2.12.0+cu130 and Triton 3.7.0 as on the RTX
5070; RTX 4090 in EU-RO-1, driver 595.112.13, compute capability 8.9; RTX 5090 in EUR-NO-1, driver 595.112.13, 12.0), with the
research code and with `basin_tiny.load_model`:

| | RTX 5070 (reference) | RTX 4090 | RTX 5090 |
|---|---|---|---|
| Released model against the research code on the same GPU | NASA 250 / 250, operational 250 / 250 identical, bit for bit | 250 / 250, 250 / 250 | 250 / 250, 250 / 250 |
| Version chosen, load-time check | `full`, passed | `full`, passed | `full`, passed |
| Request shapes (44) run by the kernels / by plain PyTorch | 44 / 0 | 2 / 42 | 42 / 2 (the 64-step histories' shape: 2 rows, 2 variates, 2 patches) |
| Graphs | 37 recorded, 1,075 replays, no fallback | 37 (35 of plain PyTorch), 1,075 replays, no fallback | 37 (2 of plain PyTorch), 1,075 replays, no fallback |
| A second pass over the 500 cases gives the first pass's bits | yes | yes | yes |
| Median time of one forecast (100 NASA cases) | 1.3 ms (quiet machine, 4,985 cases) | **2.8 ms** | **1.03 ms** |
| `modes_test.py` | all passed | all passed | all passed |
| nMASE / nCRPS of the 250 NASA cases (the research code's are the same to every printed digit) | 0.60653 / 0.55305 | 0.60650 / 0.55308 | 0.60647 / 0.55308 |
| nMASE / nCRPS of the 250 operational cases | 0.57214 / 0.47393 | 0.57221 / 0.47397 | 0.57219 / 0.47395 |
| Forecasts against the RTX 5070's (the research code's differ from the RTX 5070's by the same amount) | | 0 / 500 identical; NASA median value difference 5.1e-4, 99th percentile 1.2e-2, largest 0.34 of the history's standard deviation | 0 / 500 identical; 4.7e-4, 1.3e-2, 0.37 |
| A case's MASE against the RTX 5070's (research code) | | NASA median 0.025%, largest 3.1%; operational 0.028%, 1.7% | NASA 0.024%, 2.7%; operational 0.033%, 3.3% |

So on each GPU the released model reproduces the research code on that GPU in every one of the 500 cases, and the GPU types agree with the
RTX 5070 to the third or fourth digit of the scores only because plain PyTorch itself does: a forecast made on one GPU type is not bit for bit the same
as the same forecast made on another, whatever the code. The price of exactness is speed where the kernels do not match. On the RTX 4090 (sm89) the
kernels give plain PyTorch's bits for 2 of the 44 request shapes only, so most requests run recorded plain PyTorch: 2.8 ms, against the 1.16 ms the tolerance
rule gave there and the 25 ms of launching plain PyTorch operation by operation. On the RTX 5090, which has the same compute capability as the RTX 5070 but
170 instead of 48 multiprocessors, the kernels match for 42 of 44 shapes (1.03 ms, as before). Why the kernels differ on sm89 was not diagnosed
(`deep_parity.py` on a 4090 would show the first internal tensor that differs); keeping the kernel stages that are exact on that GPU, per stage, could bring some of
the speed back. Raw results: `results/basin_tiny_release/rtx5070_exact/`, `rtx4090_exact/` and `rtx5090_exact/` (`check.json`, `forecasts.npz`,
`modes_test.log`), scored with `score_cross_gpu.py`.

#### Earlier: the first rentals and a tolerance rule (2026-12-19 to 2026-12-28), withdrawn

The first rental (2026-12-19, RTX 4090 in EUR-NO-1) used the same exact check without the graphs of plain PyTorch: the released model matched the research
code 250 / 250 on that GPU, but the per-shape check failed for 39 of 41 shapes, so those ran launch by launch (median 25.0 ms, `pytorch` alone 23.5 ms).
To keep the kernels on other GPU types, both checks were then relaxed to accept differences of up to 5e-3 of the history's standard deviation (median) and 5e-2 (99th
percentile): the RTX 4090 ran at 1.16 ms and the RTX 5090 at 1.02 ms (247 of 250 cases identical to the research code there). That rule was **withdrawn on
2026-12-28** because it lets single values of a forecast move by up to 0.32 of the history's standard deviation on the RTX 4090 (the research code itself moves
by about as much between GPU types, but a few digits can matter for series of small scale); the rule, its test and the `tolerance=` option were removed, and the graphs
of plain PyTorch above replaced it.

Two RunPod community-cloud RTX 5090 hosts tried first were unusable: on one the CUDA driver did not start (`cuInit`
returned 999, "unknown error", although `nvidia-smi` saw the card), the other could not reach Docker Hub (DNS failure) and
never started its container. Together with the two broken community RTX 4090 hosts of the first rental, none of four
community hosts worked; all three secure-cloud rentals did.

### On a CPU: plain PyTorch, and a second thread team for the largest products

On a CPU Basin-Tiny runs plain PyTorch in float32. On the development desktop (Ryzen 5 7600X3D, WSL2, torch 2.12.0 with MKL, 6 threads) one forecast takes a
median of 75.0 ms over the 4,985 NASA cases (72.1 ms in the morning of the same day: the machine drifts by a few percent between runs). Matrix products and attention
are 55 to 65% of that time and run at about half of what the six cores can do (MKL does not fill a core with one thread; with 12 threads the same products run
1.9 times as fast); the rest is about 1,300 small operations per model call. Histories of 128 steps or fewer take three model calls. Because the thread count
decides the last bits of a CPU forecast (the research code's too), the process cannot simply use more threads. What does keep every bit is to cut each large product
(200 MFLOP and more) of a history of 1,024 steps or more in two and run the halves on two thread teams of 6 (`cpu_split.py`, the `pytorch-split` implementation, tried first by
`load_model` on a CPU and kept when a timing at load shows a gain of at least 15%; `BASIN_CPU_SPLIT=0` turns it off). Shorter histories have no product that large and run plain PyTorch.
Each product shape is compared once with the whole product.

| All 4,985 NASA cases, 6 threads | Median | Mean | 95th percentile | 1,024 steps | 2,048 steps |
|---|---:|---:|---:|---:|---:|
| plain PyTorch, morning study | 72.1 ms | 79.7 | 157.6 | 80.1 | 150.1 |
| plain PyTorch, evening, before | 75.0 ms | 84.4 | 171.3 | 83.9 | 156.5 |
| `pytorch-split` | **69.8 ms** | 77.4 | 140.3 | 74.6 | 121.4 |
| plain PyTorch, evening, after | 72.9 ms | 81.9 | 165.4 | 82.7 | 156.9 |

The median is 3 to 7% lower, and the three plain runs differ by up to 4% among themselves, so that part is small; the long histories gain clearly: 20% at 2,048 steps, 7 to 11% at 1,024, 11 to 18% at the 95th percentile.
64 to 512 steps are the same as plain PyTorch within the drift between runs.
Basin-215M, whose products are larger, gains 22% at the median (`BASIN_215M_FULL_LATENCY.md`). Checked on the CPU through the entry point: parity 260 of 260 and 64
of 64 batched, edge cases, fuzz 200 of 200, and 300 NASA, operational and validation cases (three calls each) identical to the live research code; at 1 and 12 threads
the module equals the research code as well. What else was measured and rejected (thread counts, oneDNN, pre-packed weights, bf16, parallel model calls) is in
`src/16_basin_tiny_kernels/FULL_LOG.md`, section "CPU".

## Reproduce

```bash
python src/16_basin_tiny_kernels/make_release.py
python src/16_basin_tiny_kernels/cross_gpu_check.py make     # reference machine; `check` on the other one
python src/16_basin_tiny_kernels/modes_test.py
python src/16_basin_tiny_kernels/cpu_split_test.py                       # the CPU split: exact for every kind of call
python src/16_basin_tiny_kernels/parity.py --device cpu --threads 6 --batched --module src/16_basin_tiny_kernels/basin_tiny.py
python src/16_basin_tiny_kernels/cross_gpu_check.py check --save forecasts.npz     # on each GPU; then score_cross_gpu.py on the saved files
python src/16_basin_tiny_kernels/cold_start.py
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny.py
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --ref HEAD --ref-file src/16_basin_tiny_kernels/basin_tiny_triton.py --passes 15
python src/16_basin_tiny_kernels/parity.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --batched
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py
python src/16_basin_tiny_kernels/full_unit.py
python src/16_basin_tiny_kernels/graph_timeline.py --length 256 --covariates 3
python src/16_basin_tiny_kernels/graph_cost.py
```

```python
import basin_tiny_full as full

model = full.load_model(checkpoint_path, torch.device("cuda"))
quantiles = full.forecast_one(
    model, torch.device("cuda"), history, covariates
)  # (9, 112), guarded by the history
```

## Caveats

* Numbers are for this machine (RTX 5070 in WSL2, torch 2.12.0+cu130, triton 3.7.0); the gain of zero copy and of the concurrency depends on the driver stack and the GPU.
* The first request of a shape runs eagerly and records the graph (median 71 ms for the 35 shapes of the benchmark set); the graphs of up to 64 shapes are kept (about 556 MiB of GPU memory for the benchmark set); `model.clear_graphs()` drops them.
* Bit-identity is that of the Triton version (a graph replays its kernels on the same buffers). It is verified on one GPU (RTX 5070, sm120) under torch 2.12 and 2.14; on another GPU the load-time check of `basin_tiny.py`, the per-shape self-check of the Triton version and the check of every capture decide what runs.
* One model object per thread. `basin_tiny_full.py` needs `basin_tiny_triton.py` and `basin_tiny_pytorch.py`.
