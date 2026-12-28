# Full custom version: CUDA graph replay, optimization log

Third inference version of Basin-Tiny (`basin_tiny_full.py`): the Triton kernels of `basin_tiny_triton.py` recorded as CUDA graphs, one per
request shape, with the parts of the model that do not depend on each other running at the same time inside the graph. A forecast is bit for bit
the one of `basin_tiny_triton.py`, of `basin_tiny_pytorch.py` and of the research code. Work done on 2026-12-18 (afternoon) on branch
`perf/basin-tiny-kernel-optimization`, same machine and protocol as the two logs before (`OPTIMIZATION_LOG.md`, `TRITON_LOG.md`): RTX 5070 12 GB in WSL2,
torch 2.12.0+cu130, triton 3.7.0, `bench_latency.py` (120 real requests, median over all samples). Needs an NVIDIA GPU; on CPU, for shapes the Triton kernels do
not cover and for batches it runs the code of the Triton or pure version.

## Result

Median latency of one forecast on the GPU (120 real requests, 15 interleaved passes, commit `f14158f`): **1.47 ms** against 3.41 ms for the Triton version (**2.3 times
faster**; the median of the per-request ratios is 0.343) and 21.66 ms for the pure PyTorch version (**15 times faster**; per-request ratio 0.048); the research code the work started from took
33.4 ms (23 times). Mean 35.16 -> 5.11 -> 1.55 ms (pure, Triton, full custom), 95th percentile 64.7 -> 10.1 -> 2.26 ms, fastest request 0.93 ms. The forecasts are bit for bit those of the research code.

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pure PyTorch, median ms | 61.6 | 62.3 | 20.8 | 21.1 | 21.0 | 21.1 |
| Triton, median ms | 8.6 | 8.7 | 2.8 | 2.9 | 3.0 | 3.4 |
| **Full custom**, median ms | **1.9** | **2.0** | **1.0** | **1.1** | **1.2** | **1.8** |

Fixed single-request probes: 128 steps 2.06 ms, 256 steps 0.97 ms, 1,024 steps 1.28 ms. Histories of 128 steps or fewer take three model calls (the 2x upsampled passes of
the scoring recipe), the others one. The first request of a shape runs eagerly and records its graph (median 71 ms for the 35 shapes of the benchmark set, 1.4 s for the very first one, which compiles
the kernels); the 35 graphs hold 556 MiB of GPU memory on top of the 190 MiB of the model; dropping them takes 14 ms (`graph_cost.py`).

## How a request runs

1. **The key.** A request has one history (up to 2,048 steps are used), 0 to 7 covariates. The graph of a request depends on the number of 32-step patches of the
   history, the number of variates (a request without covariates carries one masked NaN covariate row) and whether that row is masked; for histories of 128 steps or
   fewer, which take three model calls (the 2x upsampled passes of the scoring recipe), on the exact length. The host pads the history on the left with the NaN the model pads
   it with itself, so one graph serves all lengths of a patch count (the NaN of the pad is the positive one in both rows of the mirror pair, as in the model).
2. **First request of a key**: run eagerly twice (compiles the kernels, creates the plan of the shape and its buffers, the calibrations of the Triton products and the
   self-check of the shape against the pure forward), then recorded with `torch.cuda.graph` on a side stream, and one replay is compared bit for bit with the eager run of the
   same request. A shape the Triton kernels do not cover, a failed capture, a capture during which a cache grew, or a replay that differs: that key runs eagerly (the
   Triton version) from then on. The forecast of the first request is the eager one.
3. **Later requests**: the host writes the mirror pair into a page-locked buffer (6 us), launches the graph (20 us), forms the two bounds of the guard from the history while the GPU works (25 us that
   used to come after the wait) and waits; the result is in a second page-locked buffer and is clamped straight from it.
4. **What the graph contains**: the upload, every kernel of the Triton forward, the end of the request, the download; for a three-call request all three model calls and
   the glue between them. About 200 kernel nodes for a one-call request, 600 for a three-call one.
5. **What runs at the same time inside the graph**: (a) the part of the copy/trend head that needs the history only (z-space, coupling of the variates, pattern lookup, read-outs,
   gates, trends: `FusedHeadFull.pre`, the code of `FusedHead.forward` up to the point where the transformer enters) runs on a second stream beside the embedding and the 12 layers;
   the mixer, mix and decode (`post`) wait for both; (b) of the three model calls of a short history the first (on the history itself) does not depend on the other two and runs beside them;
   the second and third are a chain (the third reads the median forecast of the second).
6. **Zero copy**: kernels read the history from, and the finish kernel writes the result to, the page-locked buffers directly (unified addressing; the model gets a CUDA tensor
   over the pinned memory made with `__cuda_array_interface__`). No transfer of the copy engine is left in the graph. `prepare()` tests this with a small kernel and
   falls back to staging buffers and transfers when it does not work.

## Why graphs do not just work: what a graph holds on to

A graph records the addresses of every buffer its kernels touch. What that took (each point was a failure first, see `full_unit.py`):

* **The plans of the shapes** (the scratch buffers of a shape) are in a cache that drops old entries: the graph entry holds them.
* **The constants of the model** (per-shape tensors in six caches) must not be evicted: their limits are set to a huge value on the model.
* **After a capture the Triton launcher has to follow the caller's stream again** (`tri._STREAM`): a stale handle of the side stream let the features kernels of a later eager
  single-variate batch race with the ATen kernels around them.
* **Graphs are dropped together, never one at a time.** With the allocator's expandable segments on (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), destroying one graph and
  freeing the buffers of its shape while other graphs were alive made later replays of other graphs fail with an illegal memory access (reproduced with the request sequences
  of `fuzz.py`, seeds 302/303 with 32 to 64 graphs cached; not with a cache of 6 or 12, not with 1,000, not when the dropped graphs *or* their plans were kept alive;
  poisoning the memory of a dropped plan while keeping it allocated changed nothing, so no graph reads its contents: the cause was not found and is probably in the allocator).
  When the cache of graphs (64) is full the next new key drops all graphs, plans and the memory pool at once. The default allocator never showed the problem.
* `fuzz.py` swallows exceptions (a request that fails in the module and in the original counts as identical): the request sequences were replayed with a loop that raises
  (`full_unit.py` and the loop of the log) to find this.

## Changes

| # | Commit | What | Effect |
|---|---|---|---|
| 1 | `4b0054e` | one graph per request shape, the head beside the layers, the first call of a short history beside the other two | median 3.37 -> 1.88 ms against the Triton version |
| 2 | `6b93c4b` | the history is read from and the result written to pinned host memory by kernels (no copy-engine node) | replay 1,075 -> 924 us at 256 steps, median 1.88 -> 1.78 ms |
| 3 | `f048fa1` | start-up test of zero copy, staging path as fallback | none |
| 4 | `a323f80` | `graph_timeline.py`, switch of the call overlap | none |
| 5 | `a5859b1` | the head forks after the embedding and is recorded after the layers; in a three-call request the chain of the second and third call is recorded first | 1,024 steps: replay 1,466 -> 1,162 us; median of the protocol 1.79 -> 1.49 ms (1,024 steps 1.5 -> 1.2, 2,048 steps 2.1 -> 1.8) |
| 6 | `74293d8` | the bounds of the guard are formed on the host while the GPU runs; the result is clamped straight from the page-locked buffer (no copy) | one request at 256 steps 990 -> 970 us; protocol -1.3% |
| 7 | `f14158f` | the features stage: `_k_f2` over a grid (row, block of 64 positions) instead of one program per row, `_k_f1` with a block that fits the series | `_k_f2` 13 to 25 us -> 2.5 to 10, `_k_f1` 5.9 -> 1.6 to 3.7 us; protocol -1.7% |

Effect of the two kinds of concurrency on a three-call request of 64 steps (GPU time of a replay): everything in sequence 3,016 us, head beside the layers 2,547 us, plus the first call
beside the other two 1,790 us.

## Platform measurements (WSL2, RTX 5070)

* **The torch profiler sees the kernels of a graph** (start, duration, per node), Nsight Systems does not trace the GPU under WSL2 (`graph_timeline.py`).
* **A hand-over between the copy engine and the compute engine costs 50 to 100 us**: a replay with an upload node and a download node had 108 us of idle time between the upload and the
  first kernel and 44 us between the last kernel and the download (a graph of one kernel: 39 us launch plus wait; the same with an upload and a download: 127 us). A kernel that reads and
  writes pinned host memory (about 20 us per access phase) replaces both.
* **Graph launch** (`cudaGraphLaunch`): 17 us of CPU for the 200-node graph without memcpy nodes, 39 us with them. Waiting by `synchronize()`, by polling the stream or by an event costs the same.
* **A chain of dependent kernels in a graph costs about 1.3 us per kernel** at the least; the front end dispatches roughly one to two kernels per us. Parallel branches of 100 tiny kernels
  take 1.2x (two), 2.2x (four), 3.6x (eight) of the time of one: concurrency helps, but not for free.
* **Programmatic dependent launch in a graph**: 16% on chains of kernels with no work, nothing for kernels with 3 us of work (the dependent kernel does not start before the previous one has ended).
* Stream priorities (main chain high, head low) changed nothing (0.3%).
* **The graph dispatches ready kernels in the order they were recorded, and a copy-engine node waits behind them.** With the head recorded before the layers, the replay of a 1,024-step request had no
  overlap at all (the sum of the kernel durations equalled the busy time) and its embedding started at 438 us: the first node of the embedding's cuBLAS call (a memset of a split-K workspace, for some shapes) sat
  behind 330 us of head kernels. Forking the head after the embedding, and recording it after the layers, gave 1,466 -> 1,162 us. Moving the fork to after the first, second or fourth block changed
  nothing (+-2%). `graph_timeline.py` and the scan of all 36 shapes show this kind of thing at once.
* **The GPU's clock runs 4 to 5% slow against the host's.** A graph with a stamp kernel (`%globaltimer`) before and after a busy kernel: 125.6 us on the GPU clock, 130.8 to 131.9 us on the host clock, and
  the same ratio at 15 us (`clock_check.py`). Every time taken from events or from the profiler in this log is 4 to 5% below the wall time; the latencies of the protocol are host times and are not affected.
* **The idle gap in the timeline of one replay is an artifact of the profiler.** Every one-call shape showed one gap of 23 to 110 us at about 90 us into the replay; it changed from run to run (27, 85, 5 us) and
  with the position of the fork, while the time of back-to-back replays did not change at all, and the final timelines even charged 156 us to the float64 `asinh` of the features (18 us everywhere else). A graph
  has no hidden stall; a single timeline is good for the order and the durations of the kernels, not for the gaps.
* **Where the host's time goes** (256 steps, three covariates; flag kernels at the start and the end of the graph write a stamp to pinned memory behind a system-scope fence, the host spins on them): the launch call
  returns after 19 us, the host sees the start 31 us after the call began (the GPU needs 12 us more), the end 912 us after the start was seen (869 us on the GPU clock), and `synchronize()` returns 15 us after that.
  Spinning on the output buffer instead of waiting (the output poisoned before the launch, read by the host until no poison is left), with or without a fence or write-through stores in the finish kernel, saw
  the result at most 5 us before `synchronize()` returned: not worth a busy-waiting host.
* **Crashed runs leave 1 to 3 GB core dumps** in `%TEMP%\wsl-crashes` on C: (`ulimit -c 0` does not stop them): C: filled up twice and cut off the tool output. The folder is now a junction to drive D.

## Where the time goes

A replay of a 256-step request with three covariates (about 930 us, GPU busy 912 us of it; 199 kernels):

| Part | us | Kernels |
|---|---|---|
| features (float64 statistics of the history) | 64, since commit 7 about 50 | `_k_f1` 6.5 -> 3, `_k_f2` 16 -> 2, `_k_f3` 14, float64 `asinh` 18, three scans of 2.5 each |
| embedding MLPs of patches and origin | 43 | cuBLAS k8 products (5 to 8 each), the head's z-space and coupling beside them |
| 12 blocks | about 750 | out-projection + residual + norm 18 x 15, attention 18 x 5.7, `qkvg` 12 x 6.7, up 8.5, down 6.4, `_k_phase_u` 12 |
| tail (final norm, decode, state, mixer, mix, decode, finish) | 75 | `_k_mix` 14, `_k_decode` 12, `_k_lin_pair` 8, `_k_decode_q` 8 |

The host adds about 100 us (about 80 since commit 6): fill 6 (15 for a three-call request), launch 20, 12 until the first kernel starts, 15 from the end to the return of the wait, the guard in numpy 25
(now hidden behind the GPU) and the copy out 4 (gone). At 2,048 steps the layers are throughput bound (the matrix kernels reach about 70% of the peak of `mma.sync`), little is left there.

## Tried and rejected

* **Prefetching the weights of the next block into the L2 cache** from a third stream (PTX `prefetch.global.L2`; the weights of the 12 blocks packed in one array): the replay got 12 us slower
  (876 -> 888); between two replays the weights are mostly in the cache (the 51 MB are about the size of the L2), and the 12 extra nodes cost.
* **The out-projection split over the columns, with all loads of a program issued first**: 10.2 us against 7.0 us for the loop version and 12.8 us for the fused kernel.
* **A cooperative out-projection + residual + norm** (three programs per row tile of 16 rows with 128 columns each, exchanging the squares through global memory and a counter with
  release / acquire atomics; `triton_unit`-style check: every output identical, every counter exactly 3): 12.8 -> 10.1 us at 96 rows, 13.3 -> 12.4 at 288, 13.0 -> 14.5 at 544. Not worth a kernel that
  has to be co-resident.
* Moving the norm into the prologue of the kernels that read it was rejected in the Triton stage (8 to 150 us); stream priorities and programmatic dependent launch: see above.
* **The phase product (`_k_phase_u`, float32, 12 slices of fused multiply-adds) inside the out-projection kernel of the layer before it**: the outputs are bit-identical for six shapes and every slice count
  (the same norm sums when 16 or more encoder rows), but the fused kernel takes 36 us where the two kernels take 12.9 + 9.4 = 22.3 us (and 197 us for 680 rows): cutting the slices of 32 columns out of
  registers and 12 float32 `dot`s in the epilogue cost far more than the kernel it removes.
* **Stream priorities** (main chain high, head low): 0.3%. **Fork of the head after block 0, 1 or 3** instead of after the embedding: within 2% either way.
* **`_k_phase_u` as an explicit chain of fused multiply-adds per (row, head)** (384 `fma` with the loads inside, instead of 12 float32 `tl.dot`s): bit-identical for eight shapes, all six slice counts
  and four magnitudes of the data, but 18.6 to 20.6 us against 7.5 to 10.8 us. Other warp and stage counts for the existing kernel: none is faster than 4 warps.
* **`_k_decode`** (float64 `sinh` of nine columns per row, 12 us): other block sizes and warp counts change nothing (12.0 us for 1 to 4 warps and 16 to 128 rows per program), issuing all loads first
  saves 1.2 us. The nine `sinh` run one after the other in every thread; only a layout with one column per lane and a scan for the running maximum would help (at best about 5 us).
* **`_k_f3` with fewer patches per program** (the features' float64 kernel, 14 us): the time of a program is the same (about 12 us) for any number of patches, so more programs only add waves (87 us for one
  patch per program at 2,048 steps). Replacing the float64 `asinh` of ATen (18 us, bound by the few float64 units) needs a libdevice `asinh` that gives the CUDA library's bits: not tried.
* **A graph per request length** instead of per patch count: 120 graphs for the benchmark set instead of about 40; kept only for the three-call requests, whose glue depends on the length.

## What is left (estimates for a 256-step request, about 860 us on the GPU clock)

| Idea | Gain | Cost |
|---|---|---|
| the glue between the model calls of a short history (about 10 small ATen kernels between the second and the third call, 8 after the third; elementwise float32) as two kernels | about 20 us for requests of 128 steps or fewer | low |
| `_k_mix` with its loads issued first, `_k_decode` with one column per lane | about 10 us | medium |
| the float64 `asinh` and `_k_f3` of the features (32 us, bound by the float64 units) | about 10 us | medium (the bits of `asinh`) |
| the embedding MLPs (11 cuBLAS kernels, 31 us) as three Triton kernels in the order of cuBLAS | about 19 us | high (split-K orders) |
| the attention of PyTorch's memory-efficient kernel (`fmha_cutlassF`) in Triton, fused with the gate, the out-projection and the norm | 80 to 110 us | high (the numerics of the CUTLASS kernel have to be reproduced) |
| a persistent kernel for the layers | up to 300 us | very high |

## Verification

Rule for every commit: the forecast stays bit-identical to the research code on the GPU. The campaign on the final commit (`f14158f`, logs in `results/basin_tiny_kernels/full_campaign_final2*.log`):

| Check | What | Result |
|---|---|---|
| `full_eval.py --module` | every NASA forecast (4,985) and every validation forecast (3,058), research code against the full custom version, one request at a time | 4,985 of 4,985 and 3,058 of 3,058 identical (nMASE 0.744815, nCRPS 0.667172 from both) |
| `parity.py --batched` | 260 requests and 64 batched calls against stored outputs of the research code | 260/260 and 64/64 identical |
| `fuzz.py` | whole-model random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, batches, masks), seeds 401 to 405 (and 411, 421, 431, 432 and others on commits before) | 3,000 of 3,000 identical on the final commit |
| request sequences of `fuzz.py` replayed with a loop that stops at the first CUDA error | 4 sequences of 500 requests (seeds 311 to 314) with 64 graphs cached: about 220 graphs captured and 192 dropped per sequence; also seeds 321, 322 | no error |
| `edge_cases.py` | float64 and strided arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the maximum length | all identical |
| `full_unit.py` | the guard split in two against `guard_np` (4,000 random and extreme cases); the features stage against that of the Triton module (33 contexts, every tensor); replays after other shapes were freed, the free GPU memory overwritten with NaN and the plan cache of 3 plans churned (24 of 24); eager requests between replays (36 of 36); graphs dropped and rebuilt; the path without zero copy (14 of 14) | all identical |
| default allocator | parity, `full_unit.py`, fuzz (600), two request sequences, without `expandable_segments` | identical, no error |
| capture | the first replay of every graph is compared with the eager run of the same request (a graph that differs is not used) | built in |

## Reproduce

```bash
# in WSL2 / Linux with an NVIDIA GPU, torch and triton
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --ref HEAD --ref-file src/16_basin_tiny_kernels/basin_tiny_triton.py
python src/16_basin_tiny_kernels/parity.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --batched
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py
python src/16_basin_tiny_kernels/fuzz.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --n 600
python src/16_basin_tiny_kernels/edge_cases.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py
python src/16_basin_tiny_kernels/full_unit.py              # stress, streams, pool, copy engine
python src/16_basin_tiny_kernels/graph_timeline.py --length 256 --covariates 3 --dump timeline.txt
python src/16_basin_tiny_kernels/graph_probe.py            # does the Triton forward capture at all
```

## Exact on every GPU: recorded plain PyTorch where the kernels do not match (2026-12-28)

The Triton kernels add up in the order cuBLAS and the reduction kernels use on the RTX 5070; another GPU type adds up in another order. The tolerance rule of
2026-12-19 (5e-3 of the history's standard deviation) was withdrawn: it let single values move by up to 0.32 of the standard deviation on an RTX 4090, and a few digits can matter for
series of small scale. Since then a forecast is the very bits of plain PyTorch on the GPU it runs on, on every GPU.

* **Per-shape modes** (`BasinTinyTriton._mode`, decided once per (batch, variates, patches, variate mask)): `kernels` (the Triton forward, used only if it gave the bits of the pure
  forward on two synthetic series on this GPU), `hybrid` (the pure forward with the Triton features and head stages, for shapes the layer kernels do not cover, checked the same way) or
  `pure` (plain PyTorch only). `model.mode_counts`, `model.rejected` and `model.rejected_shapes` report them; `BASIN_TINY_FORCE_PURE=all|some` forces shapes onto `pure` for tests.
* **Graphs of plain PyTorch.** `basin_tiny_full.py` used to record only shapes whose calls all ran the kernels; a shape that failed the check ran launch by launch (19 ms, 55 ms for three calls). The
  pure forward captures fine (no host syncs): probe on the RTX 5070, 256 to 1,024 steps, 2.8 to 3.3 ms per replay against 18.5 ms eager, the replay's bits equal to the eager run's.
  So `_capture` now records every call whatever its mode (only a call in `kernels` mode needs its plan), and an entry whose calls include plain PyTorch reads its history from a staging buffer on the device
  instead of directly from page-locked host memory (plain PyTorch reads the input many times, the kernels once; `ent.zero`), and does not overlap its calls. The first replay of every graph is still compared with the
  eager run. Request medians on the RTX 5070 with every shape forced onto plain PyTorch (`BASIN_TINY_FORCE_PURE=all`, machine shared with other jobs): 8.0 to 8.5 ms for 64 to 128 steps (three calls), 2.9 to 3.5 ms for 256 to 1,100 steps, 5.3 ms for 2,048 steps with five covariates,
  against 1 to 2.2 ms for the kernels and 18 to 56 ms for plain PyTorch launched operation by operation.
* **Checks.** `full_eval.py --repeat 3` on every NASA (4,985), operational (4,330) and validation (3,058) case, every call compared with the research code: identical in all 12,373 cases with the kernels, with all shapes forced onto plain PyTorch and
  with a third forced (nMASE / nCRPS NASA 0.744815 / 0.667172, operational 0.557269 / 0.480311, validation 0.537262 / 0.487148 from both); `parity.py --batched`, `edge_cases.py`, `fuzz.py --n 300` identical in the same three modes; `full_unit.py`
  and `modes_test.py` pass. On rented GPUs (`cross_gpu_check.py`, 250 NASA + 250 operational cases): RTX 4090 500 / 500 identical to the research code on that GPU (kernels used for 2 of 44 shapes, 2.8 ms), RTX 5090 500 / 500 (kernels for 42 of 44, 1.03 ms);
  details in `docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md`.
* **CPU (float32, 6 threads).** `full_eval.py --device cpu --limit 150` through `basin_tiny.py`: 150 of 150 NASA and 150 of 150 operational forecasts identical to the research code; `parity.py --device cpu --batched` 260 of 260 and 64 of 64 identical. The stored CPU oracle of 2026-12-17 no longer matched even the unchanged pure module (12 of 260: the CPU's library results depend on the machine, torch and thread settings), so it was made again on 2026-12-28 (`make_oracle.py --device cpu --threads 6`, MKL and OpenMP threads 6).
* **Not done:** finding which Triton stage differs on sm89 and keeping the other stages (`deep_parity.py` on a 4090); overlapping the three calls of a short history in the plain-PyTorch graphs (about 3 ms of 8 ms).

## Caveats

* Numbers are for this machine (RTX 5070 in WSL2, torch 2.12.0+cu130, triton 3.7.0). The gains from zero copy and from the head beside the layers depend on the driver stack (the 50 to 100 us
  hand-over of the copy engine is a WDDM effect) and on the GPU.
* Bit-identity is that of plain PyTorch on the GPU it runs on, on every GPU: a graph replays its kernels on the same buffers, the first replay of each graph is compared with the eager run, and a shape for which the Triton kernels
  do not give plain PyTorch's bits on this GPU runs plain PyTorch, recorded as a graph (see the section above).
* A new shape costs the two eager runs, the capture and one replay: 100 to 300 ms once. Memory: the graphs and plans of up to 64 shapes (about 556 MiB in the benchmark set); `clear_graphs()` frees them.
* One model object per thread, as before; the first request of a shape is not fast (it runs eagerly).
* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` works (graphs are dropped together); a graph is never destroyed alone while others are in use.


## CPU: where the time goes, and what a second thread team gives (`cpu_split.py`, implementation `pytorch-split`)

2026-12-28, Ryzen 5 7600X3D (6 cores / 12 threads) under WSL2, torch 2.12.0 with MKL 2024.0, 6 threads, float32. On a CPU Basin-Tiny is plain PyTorch:
75.0 ms median over the 4,985 NASA cases (72.1 ms in the morning of the same day: the machine drifts by a few percent between runs).

**Where the time goes.** Time per stage of one forecast (the model's stages timed one after the other; three model calls for 64 steps):

| Request | Total | 12 blocks | Copy/trend head | Decode | Features | Outside the model |
|---|---:|---:|---:|---:|---:|---:|
| 64 steps, 3 covariates (3 model calls) | 84.9 ms | 67.7 | 9.2 | 3.9 | 1.3 | 2.5 |
| 256 steps, 3 covariates | 39.6 ms | 31.2 | 4.9 | 1.4 | 0.7 | 1.2 |
| 2,048 steps, 5 covariates | 179.5 ms | 150.3 | 22.0 | 1.9 | 2.2 | 2.8 |

Matrix products and attention are 55 to 65% of the time (22 of 38 ms at 256 steps, 133 of 177 ms at 2,048; the profiler gives `aten::mm` 57.5% of all
operation time over the 120 requests), the rest is about 1,300 small operations and 900 views per model call (4 to 14 us each). The products run at 380
to 400 GFLOP/s when they have 400 rows or more, at 200 to 330 with fewer, which is about half of what six cores can do: MKL with one thread per core
does not fill a Zen 4 core, and the same products with 12 threads run at 700 to 760 GFLOP/s.

**What does not help, exactly or at all** (Basin-Tiny, 120 requests, medians): the thread count decides the last bits of a forecast (the research code's too:
`silu`, `sigmoid` and `softmax` are cut into one chunk per thread and a chunk's vectorised body and scalar tail round differently; MKL's
products do not depend on it), so only 6 threads give the 6-thread forecast: 1, 2, 3, 4, 5, 6, 8, 12 threads take 120.5, 87.4, 83.3, 75.2, 72.3, **68.3**, 66.5,
69.1 ms, and with 12 threads the products get 30% faster but the small operations 40% slower (probably the idle workers spinning on the sibling threads), a wash. Switching
the team size around each product is bit-identical but 5.5x slower (the OpenMP team is resized twice per product), a passive wait policy 3x slower, oneDNN
products are no faster and differ in 90% of the last bits, MKL's pre-packed weights and its instruction-set switches give the same bits and the same speed.
Running model call 1 (independent of calls 2 and 3) on a second thread beside calls 2 and 3 changes nothing (64 steps: 79.8 against 80.1 ms): the interpreter
lock serialises the small operations that are most of the time of a call. bf16 autocast on the CPU has no effect (the model keeps its float32 path there).

**The split.** The one thing that uses the second hardware thread of each core without touching the thread count of the process is the one described
for Basin-215M above (`src/19_basin_215m_kernels/FULL_LOG.md`): every product of at least 200 MFLOP (Basin-215M: 100) of a history of 1,024 steps or more (shorter ones have no product that large and run plain PyTorch) is cut in two at a multiple of 64 rows or
columns, one half runs on a helper thread with its own team of 6 threads, each shape is compared once against the whole product, and `load_model` times a
1,024x384x1984 product both ways first (at least 1.15x, median of three attempts). Basin-Tiny's products are small: below 200 MFLOP the hand-off to the
helper (50 to 100 us) costs what it saves (a threshold of 20 or 50 MFLOP made 64 to 256 steps 10 to 25% slower, one of 500 MFLOP gave less on the long
histories). The two copies of `cpu_split.py` (here and in `src/19_basin_215m_kernels`) are identical.

**Result** (all 4,985 NASA cases, plain and split one after the other, 6 threads):

| | median | mean | 95th percentile | 64 steps | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain PyTorch, morning study | 72.1 ms | 79.7 | 157.6 | 106.0 | 112.5 | 36.8 | 49.5 | 80.1 | 150.1 |
| plain PyTorch, evening, before | 75.0 ms | 84.4 | 171.3 | 114.5 | 118.3 | 38.9 | 52.9 | 83.9 | 156.5 |
| `pytorch-split` (as released) | **69.8 ms** | 77.4 | 140.3 | 111.3 | 114.6 | 37.9 | 51.6 | 74.6 | 121.4 |
| plain PyTorch, evening, after | 72.9 ms | 81.9 | 165.4 | 107.6 | 115.3 | 37.5 | 51.6 | 82.7 | 156.9 |

The three plain runs differ by up to 4% among themselves (the drift of this machine), so the median's 3 to 7% is small; 64 to 512 steps are the same as plain PyTorch within that
drift (an earlier version that split the products of every history, at 200 MFLOP, was up to 5% slower at 256 and 512 steps, and one with a threshold of 500 MFLOP that splits nothing at those
lengths was 0.7 to 4% slower than plain there: the machine, not the split). What the split gives Basin-Tiny is the long histories: 2,048 steps 19 to 23% less, 1,024 steps 7 to 11%, the 95th percentile
11 to 18% (the 30% of the NASA cases with 1,024 steps or more). Exactness (entry point on the CPU, 6 threads, `pytorch-split` chosen): `parity.py --batched` 260 of 260 and 64 of
64 identical, `edge_cases.py` all identical, `fuzz.py --n 200` 200 of 200, `full_eval.py --repeat 3` against the live research code on 100 NASA, 100
operational and 100 validation cases (three calls each) identical, and at 1 and 12 threads the module equals the research code (60 NASA and 60 operational cases each).
