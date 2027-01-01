# Basin-Tiny (29.8M): faster forecasts, same bits (stage 21 log)

2026-12-31. Model: `best_head.pt` of `basin_tiny_v2_1_polish` (29,832,856 parameters, float32 weights, NASA nMASE 0.7264, operational
0.5551, `val_add_v5` 0.5579 as scored by the research code and by every implementation here). Rule of the stage: **a forecast must be
identical to the research code's in every raw bit** (on the same device type, and on a CPU at the same number of threads), and the stage
is to make it as fast as possible under that rule: first on the CPU, then in plain PyTorch on the GPU.

## 1. What was built

Basin-Tiny is the `Basin220M` architecture of Basin-215M with 12 layers, `d_model = 384`, 6 heads, `d_ff = 992` (same covariate gating,
conv stem, boundary head, SurgicalCopyTrend head). The code of stage 19 is generic in those four numbers, so this folder is that code with
the four defaults changed (`basin_tiny_v2_pytorch.py`: `BasinTinyV2Config`), plus:

* **`basin_tiny_v2_graph.py` (new): the operations of plain PyTorch, replayed from CUDA graphs.** It is `basin_tiny_v2_full.py` with the
  fusion switched off (`_fuse = None`): the graph holds the ATen operations of the plain model exactly as the research code issues them,
  cuBLAS products and PyTorch's own element-wise kernels, and no generated kernel. It needs only PyTorch with CUDA, no Triton.
* **`basin_tiny_v2.py`: the entry point** with the implementations `full`, `graph`, `triton`, `pytorch`; `auto` tries full, graph, pytorch
  on a GPU and `pytorch` on a CPU. The CPU two-thread-team split of Basin-215M is not part of it (section 4).
* **`tape.py`: the head on a second stream.** In a graph the operations of the head that need only the history (about 280 of the 757
  compiled items) run on a stream of their own beside the layers (section 8.4).
* The research-code path (`research.py`), oracles, parity / fuzz / edge-case / full-benchmark tools, the release builder and the stage-20
  latency study know the new model (`basin_tiny_v2` in `src/20_latency_study/latency_all.py`).

## 2. Exactness: everything is bit-identical

Research code against each implementation, every raw bit (`uint32` views; NaN equals NaN):

| Check | Device | Result |
|---|---|---|
| parity, 260 requests + 64 batched calls (entry point, plain, Triton, graph module) | RTX 5070 | 260/260 and 64/64 identical |
| parity, 260 + 64 (entry point, plain) | CPU, 6 threads | 260/260 and 64/64 identical |
| edge cases (NaN at the end, infinity, 5,000 steps, constant, zeros) | GPU and CPU | all identical |
| fuzz, 150 random requests | GPU and CPU | 150/150 identical |
| NASA 4,985 / operational 4,330 / `val_add_v5` 3,991, three calls per case (entry point, `full`) | RTX 5070 | all 13,306 identical |
| the same through the graph module (plain-PyTorch graph) | RTX 5070 | all 13,306 identical |
| the same through the plain module (one call) | RTX 5070 | all 13,306 identical |
| NASA through the Triton module (three calls) | RTX 5070 | 4,985 identical |
| release folder from a fresh process: `auto` picks `full`; with Triton made unimportable `auto` picks `graph` (the start-up check of `full` finds no fused kernel and moves on); `full`, `graph`, `triton` against plain PyTorch, 4 calls each on 4 request shapes | RTX 5070 | all identical; release 233 tensors identical to the checkpoint |

Scores of the research code and of every implementation: NASA nMASE 0.726369 / nCRPS 0.644473, operational 0.555075 / 0.476398,
`val_add_v5` 0.557948 / 0.487481. Other GPU types (an RTX 4090, an RTX 5090) were not rented for this model: the forecasts of two GPU
types differ because cuBLAS differs; the guarantee is "the forecast of plain PyTorch on that GPU", which the load-time check and the
per-shape checks verify on every GPU.
The whole table was run again on the final code after the second round (section 8.6): the same results.

## 3. Speed on the GPU (RTX 5070, WSL2, float32)

Stage-20 protocol: every one of the 4,985 NASA cases is one call (history in, 9 x 112 quantiles out as numpy, transfers included, batch
size 1, covariates for the cases that have them), the first call of every input shape and the graph-building calls not counted.
Medians in milliseconds (mean, 95th percentile in brackets), by history length:

| Implementation | all cases | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| research code (`eval_220m_full.py` / `infer_v9.py`; the 120 requests of the bench set, interleaved with the plain module) | 24.4 | | | | | | |
| `pytorch`: plain eager PyTorch | **16.6** (16.6, 18.2) | 15.5 | 16.1 | 16.7 | 16.7 | 16.7 | 17.3 |
| `triton`: generated kernels, launched one by one | 10.3 (10.8, 14.8) | 10.0 | 10.0 | 10.3 | 10.3 | 10.6 | 14.2 |
| `graph`: plain PyTorch operations from CUDA graphs | **4.44** (5.4, 12.5) | 3.6 | 3.8 | 4.2 | 4.9 | 7.4 | 11.9 |
| `full`: Triton kernels from CUDA graphs | **3.98** (4.9, 11.7) | 3.1 | 3.3 | 3.7 | 4.4 | 6.8 | 11.1 |

Eager PyTorch is bound by the CPU that launches about 1,360 kernels one after the other (about 14.1 us each, 16.6 ms): the
plain module takes 34% less than the research code (paired on the bench set: 16.2 against 24.4 ms) only because it issues fewer
operations. The numbers of a day move with the machine: Simons-25M, timed beside Basin-Tiny in this session, read 12.8 ms on the GPU and
44.2 ms on the CPU against 13.4 and 47.9 ms on 2026-12-28 (-4% and -8%: the machine was quieter, the idle editor that had held a quarter of a core was closed), and the CPU-bound eager runs move with it more than the
graphs do. Earlier timings of this work are kept in `results/latency_study/prev_*`: the night of 2026-12-31 (00:43 to 01:00, the code
before the second round: `full` 4.10 ms, eager 17.3 ms, CPU 60.4 ms) and the evening of that day (the final code in a slower state of
the machine: 4.1 to 4.4 ms, 18.6 ms and 65.7 ms). The tables are this session's (2027-01-01, 23:28 to 23:48, a repeat of the midnight session whose numbers were 4.11 / 4.71 / 11.3 / 19.2 / 65.1 ms, kept in `results/latency_study/session_20270101_midnight/`), and comparisons are between numbers of one session.
A CUDA graph removes the launches. The fused Triton
kernels cut the count of kernels from about 730 to about 450 (`graph` against `full`: 14%), and the head's history-only kernels run on
a second stream beside the layers (section 8.4: -4.5% for `full`, -6.6% for `graph`). What remains is the GPU's own time, and
64 to 72% of it is cuBLAS float32 matrix products (`graph_timeline.py`: at 256 steps and 3 covariates 64%; at 1,024 steps 68%; at
2,048 steps with 5 covariates 72%), which run at about 5 TFLOP/s of the card's 31 because the products are skinny (a few hundred
rows) and which must stay cuBLAS's own kernels for the bits to stay (matrix products are never merged, split or re-tiled: the
Basin-215M log measured that a concatenated weight changes the bits for 455 of 460 tested row counts, and a Triton product was 1.5 to
2.3 times slower).

## 4. The CPU (Ryzen 5 7600X3D, 6 threads, WSL2, MKL 2024.0)

The CPU implementation is plain PyTorch (`pytorch`): over the 4,985 NASA cases it takes a median of **54.1 ms** (mean 82.9, 95th
percentile 266 ms; by history length 37.9 / 39.1 / 49.0 / 72.1 / 128.3 / 249.2 ms for 64 ... 2,048 steps). On the 120 requests of
the bench set (equal numbers of every history length, 0 to 5 covariates) the plain module takes 46.8 ms against 52.1 ms for the research code
(paired, same bits): 8% less.

What the time is (256 steps, 3 covariates, 54 ms): matrix products 57% (`aten::mm`, 85 calls of about 390 us), the attention kernel 4%,
about 420 small multiplications 7%, powers 3%, copies, sums, additions and the rest 29%; the layers (time attention 17.5 ms, FFN 16.7 ms,
group attention 9.8 ms) are 82% of a forecast, the head's features 2.8 ms. The median NASA forecast is 12.4 GFLOP of matrix products
(256 steps, 5 variates, 230 token rows of 54 MFLOP each) and the mean 21.5 GFLOP.

Tried, with the verdict (bits were checked for everything that was kept; "same bits" below means a measured comparison):

| Idea | Result |
|---|---|
| Large products on two thread teams (the `pytorch-split` of Basin-215M: -22% there) | Not worth it here. Per product shape against the whole product: 0.44 to 0.92x for 88 to 160 rows, 0.94 to 1.07x for 276 rows, 1.05 to 1.21x only from 552 rows and the widest products. In the model (products of at least 512 rows only): median 58.1 and 59.1 ms against 56.5 and 56.7 ms plain, 2,048 steps -3%. Same bits, removed from the entry point. |
| 12 threads instead of 6 | 2.3x slower (131.9 ms against 56.4 ms on the bench set): the pool oversubscribes. |
| 8 threads | Mean -11%, median -3% (54.5 ms), 2,048 steps -17%, 64 steps +2%: not a clear win, and the bits depend on the thread count, so the table keeps 6 threads like every other model. |
| 4 threads | 63.4 ms: products scale to 6 threads. |
| Threads pinned to one per physical core (`GOMP_CPU_AFFINITY`, `OMP_PROC_BIND`) | 50.6 to 52.9 ms for pinned and unpinned: no effect. |
| Weights not in cache | A product with 3 MB of weights takes 700 to 790 us whether it is one of 1 or one of 80 weights (244 MB): memory is not the limit. |
| Skip the masked padding variate of a univariate request | Only 15 of the 4,985 NASA cases have no covariate; the elements of `silu`, `sigmoid`, `softmax` that fall into the scalar tail of a thread chunk depend on the tensor's shape, so a smaller tensor would change bits. Not built. |
| Concatenating weights (q, k, v, gate) into one product | Exact on the CPU: MKL gives the same bits for the products of a concatenated weight as for the separate ones (0 of 168 row counts differ, for qkv + gate and for qkv + gate + out; row and column cuts of a product are bit-identical too). On a GPU cuBLAS changes the bits (Basin-215M log). The gain on the CPU is small: the 18 gate products are 5% of the time and a merged product is a few percent faster per FLOP, so about 1.5% of a forecast. Not built. |
| Computing only the target's decoder rows in the last layer | At most 8% of the FLOPs, only for long histories; not built. |
| Recording the operations and replaying them (as on the GPU) | The profiler puts about 90% of a forecast in the operations themselves, so the Python between them is a few ms at most. Not built. |

## 5. Is ten times faster than every other tiny model possible? Not with these bits

The aim set for this stage was a forecast ten times faster than the fastest other tiny model, on the CPU and in plain PyTorch on the
GPU. Peer (measured in the same session as the numbers below, same machine and protocol): Simons-25M 44.2 ms on the CPU and 12.8 ms on the GPU
in plain PyTorch (47.9 and 13.4 ms on 2026-12-28), so the targets are 4.4 ms and 1.3 ms. Measured here: **54.1 ms** (CPU), **16.6 ms** (plain eager PyTorch) and **4.44 ms** (plain PyTorch
operations in CUDA graphs); with Triton kernels 3.98 ms. Against the fastest peer that is 0.8x on the CPU, 0.8x for eager PyTorch,
2.9x for the graph and 3.2x for the kernels. The reason is arithmetic, not code:

| | Value |
|---|---|
| Matrix products of one forecast (median NASA case: 256 steps, 5 variates, 230 token rows) | 12.4 GFLOP (mean 21.5, 95th percentile 87 GFLOP) |
| CPU needed for 4.4 ms | 2.8 TFLOP/s: 3.1 times the theoretical float32 peak of the six cores (about 900 GFLOP/s with AVX-512 at 4.7 GHz); MKL reaches 330 to 475 GFLOP/s here (microbenchmarks of the model's products: 310 to 390 GFLOP/s with 6 threads, at most 475 with two thread teams on 1,100 rows) |
| CPU floor of the median case | 13.8 ms at the theoretical peak, 26 ms at the best MKL measured, 38 ms at what MKL does on these shapes; measured: 54.1 ms for the median forecast of the study (the products are 57% of a forecast) |
| GPU needed for 1.3 ms | 9.7 TFLOP/s for the products alone, with no time for anything else; cuBLAS float32 on these skinny products runs at about 5 TFLOP/s of the card's 31 (`graph_timeline.py`), and the products are 64 to 72% of a graph's GPU time |

The old Basin-Tiny reached 1.4 ms because its research recipe ran the linear layers in bfloat16 on tensor cores; this model's recipe
(and every score of it) is float32, and the rule of this stage is the same bits as that recipe.

What would change it, and what each costs in bits (measured only for TF32; nothing of this is in the release):

* **TF32 matrix products on the GPU:** the graph version takes 3.40 ms instead of 4.44 ms on the bench set (-23%): not ten times, and the
  forecasts are no longer the research code's (600 NASA and 600 operational cases: none identical in every bit, differences up to
  2.7e-5, nMASE 0.459986 against 0.460048 and 0.660042 against 0.660031).
* **bfloat16 on the CPU:** -32% on Basin-215M with forecasts off by up to 7.8% of the history's standard deviation (stage 19); not tried
  here.
* **A float32 matrix-product kernel of our own on the CPU that reproduces MKL's bits.** MKL's results do not depend on how a product is
  cut or laid out, so its sum over K runs in one fixed order; section 8.1 recovers that order (blocks of 192 along K, each a chain of fused
  multiply-adds, added in order) and builds an AVX-512 kernel that reproduces it bit for bit. It runs at MKL's speed for the median
  forecast, not faster (316 against 327 GFLOP/s at 184 rows; 447 GFLOP/s is the ceiling of the six cores with data in L1), so the CPU
  stays about 8 times short of the target with it.

## 6. Reproduce

```
bash src/20_latency_study/run_all.sh --only basin_tiny_v2            # the five configurations of the table (GPU and CPU), about 20 minutes
python src/21_basin_tiny_v2_kernels/make_oracle.py --device cpu --threads 6   # and --device cuda: the research code's forecasts
python src/21_basin_tiny_v2_kernels/full_eval.py --device cuda --repeat 3 --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py
python src/21_basin_tiny_v2_kernels/make_release.py                  # results/basin_tiny_v2_release/basin-tiny
python src/21_basin_tiny_v2_kernels/stress_branch.py 1500 basin_tiny_v2_full    # 12,000 graph replays of 8 shapes, bits against plain PyTorch (or basin_tiny_v2_graph)
python src/21_basin_tiny_v2_kernels/interleave_check.py              # GPU sleeps at four places of the generated source: forced stream interleavings
python src/21_basin_tiny_v2_kernels/fail_path_check.py               # a plan that raises after its branch work was enqueued
```

## 7. Not done

* Other GPU types were rented on 2027-01-02 (section 8.7: RTX 4090 and RTX 5090, 250 NASA cases each, every implementation identical to the
  research code on each card, the second stream in the graphs included). Not done: the full 13,306 cases on those cards, and any other GPU
  type (an A100, an H100, an older architecture): the checks at load time and on every new request shape compare with plain PyTorch on the
  GPU that runs them, so the guarantee does not depend on the card, but NVIDIA does not promise identical cuBLAS bits while several streams
  are active, and another card could choose other cuBLAS kernels.
* What is left after the second round (section 8): a smaller graph (about 10% of a graph request is the launch of its ~880 nodes and the
  wake-up), a float32 product kernel that is faster than cuBLAS on these skinny shapes and keeps its bits (a Triton product was 1.5 to 2.3
  times slower, and cuBLAS splits K for some shapes), skipping the encoder rows of the last layer on the CPU (about -6% of the FLOPs, not
  safe where MKL and cuBLAS pick another kernel for fewer rows).
* The release folder `results/basin_tiny_v2_release/basin-tiny` is built (233 tensors identical to the checkpoint, 114 MiB) and was
  smoke-tested from a fresh process on the GPU (`full`, `graph`, `triton` against plain PyTorch) and the CPU; it is not uploaded.

## 8. Second round (2026-12-31, afternoon): the last CPU lever, more CPU ideas, plain PyTorch, a second stream in the graphs

The user's next instruction was: try the one CPU lever left (an own matrix-product kernel that reproduces MKL's bits), look for more CPU
ideas, work a bit more on plain PyTorch, then on the kernels and graph replay, and stop when nothing is left that keeps the bits.

### 8.1 MKL's summation order, and a kernel of our own (CPU)

**The order is known.** The method is FPRev's: for a pair of positions (i, j) of the K axis put +2^100 and -2^100 there, 1 everywhere
else, and multiply by a weight row of ones: the result is K minus the size of the smallest subtree of the summation tree that holds
both positions (the ones inside it are absorbed), so a few probes per level give the whole tree (`mkl_order/fprev.py`). For `F.linear` in float32, with M = 24 ... 2,000 rows and N = 384 ... 1,984 columns (the tree does not depend on
either):

| K | summation tree |
|---|---|
| 384 | `chain[0..191] + chain[192..383]` |
| 992 | `chain[0..191] + chain[192..383] + chain[384..575] + chain[576..767] + chain[768..959] + chain[960..991]` |
| 1,152 | six chains of 192, added in order |

So K is cut into blocks of 192; inside a block the products are added one after the other from +0 with fused multiply-adds (`vfmadd`:
a chain with a separate multiply and add differs in 78 to 80% of the elements), and the block sums are added left to right (one rounding
each). A C emulator of exactly that (`mkl_order/emu.c`) gives 0 differing elements of MKL's result for (M, K, N) = (64, 384, 96), (230, 384, 128),
(24, 992, 64), (61, 1,152, 80), (230, 992, 384); it differs where MKL takes another path: M = 7 (3% of the elements), N = 40 (18%), K = 16
with M = 3 (70%). The earlier probe of this stage compared with one chain over all of K and found 90% of the elements different: the
blocks of 192 were what it missed.

**A kernel of our own.** An AVX-512 kernel (12 x 32 tile, 24 accumulators, weights repacked once into panels of 32 columns, blocks of 192
in k, OpenMP over the column panels) reproduces MKL's bits for every product shape of the model with M >= 13 (0 of 24 to 1,000 rows
differ; M = 7 differs, as MKL's own small-M path does) and runs

| Product (6 threads) | MKL | own kernel |
|---|---:|---:|
| M = 184, K = 384, N = 1,984 / 1,152 / 384, K = 992 N = 384 | 327 / 323 / 293 / 322 GFLOP/s | 316 / 316 / 307 / 313 |
| M = 230, 816, 1,000 (N = 1,984 or 1,152) | 337 / 362 / 368 | 316 / 318 / 328 |
| M = 13, 24 (N = 384, 1,152) | 173 / 192 | 353 / 374 |

That is the same speed as MKL for the median case (and a little slower for long histories), twice MKL's for 13 to 24 rows. The reason it
cannot do better is the machine: with the data in L1 the kernel reaches 94 to 108 GFLOP/s on one core, but 447 GFLOP/s on six (74 per
core: the all-core clock under AVX-512 on a 65 W part), and MKL is already at 75% of that. The median case has 184 rows, so nothing is
gained there; short histories would gain a few percent of a forecast. A compiled kernel has a price (a compiler at load time, a check
against MKL on every machine, since another CPU's MKL may order differently), so it is not part of the release.

### 8.2 More hardware threads (SMT): faster in a microbenchmark, unusable in the model

* MKL on 12 threads (one per hardware thread, each pinned to its own: `OMP_PLACES=cores`, `OMP_PROC_BIND=spread`) runs the model's
  products at 600 GFLOP/s against 340 on 6 threads (M = 184); unpinned it is not faster at all (159 to 345 GFLOP/s, depending on the shape).
* **Switching MKL between 6 and 12 threads around every product** (the elementwise operations must stay at 6 threads, their bits depend
  on the thread count): the forecast takes 586 ms instead of 56 ms (L = 256, same bits), 324 ms instead of 30 ms (L = 64), whatever the
  wait policy (`OMP_WAIT_POLICY=ACTIVE`, pinned or not): an OpenMP team that changes size has to wake threads from a futex sleep, and a
  wake-up costs milliseconds in this virtual machine (WSL2 on Hyper-V).
* **Two fixed teams** (a native helper thread with a team of its own takes half the columns of every product, the caller's team the other
  half; MKL's results do not depend on where the columns are cut): in an isolated loop of products it ran 1.5 to 1.9 times as fast in one
  process and 0.5 to 1.1 times in the next (the state of the host decides, the numbers flip between processes), and in the model, with
  gaps between the products, **10 times slower** (500 to 900 ms against 58 ms; bits identical): threads that wait between products go to
  sleep, and with all 12 hardware threads busy any host thread that wakes up stalls a whole barrier. Dropped; the earlier two-team split
  of Basin-215M (-22% there) does not pay for Tiny either.

### 8.3 Small exact wins (CPU and plain PyTorch)

| Change | Why it keeps the bits | Effect (paired median over 120 requests, interleaved) |
|---|---|---|
| `x.square()` as `x * x` (about 25 places in the head) | `pow(x, 2)` is `x * x` in the CPU and CUDA kernels; the power is a heavier operation on the CPU (25 against 10 us a call) | with the next row: CPU -1.6% (three passes 0.978 to 0.987) |
| the rotary swap of the attention (`index_select` with the half-exchange permutation) as an exchange of the two halves with `flip` on the CPU | pure data movement | (see above) |
| the rotated half of q and k written over its own input instead of into a new tensor plus a copy of the rest | the same additions, the same untouched values | one launch less per layer; plain GPU -0.9% (five passes 0.984 to 0.998) |

Examined and not built: skipping the encoder rows of the last layer (-6% of the FLOPs; the output rows only need K and V of the others) would
change the row counts of the products and of the attention, and MKL's small-M path (M < 8) and cuBLAS's per-shape kernels do not keep the
bits for every row count; one launch thread more for eager PyTorch (the WSL2 driver serialises: 1.78 times the time for twice the launches,
stage 19).

### 8.4 The head on a second stream inside the graph (GPU)

`tape.build` now takes `branch="head"`: the operations the model tags as the head's history-only features (about 280 of 757 compiled items)
are moved onto a second CUDA stream that forks after the patch features exist and joins before the head's final step, so the layers' and the
head's kernels run at the same time inside one graph. How it stays exact:

* The partition comes from the true dependencies through the tensors (read after write, write after read, write after write): `p0` = what
  the branch needs, then what neither needs the other, `b` = the branch, `p1` = what needs it. Nothing the branch reads or writes is written or
  read by the part that runs beside it. If an item both feeds and needs the branch, or there is not enough to run beside it, the plan stays
  sequential.
* The arena of fused-kernel results (which reuses a buffer once its last reader has run) is planned in two regions, one for each stream, so no
  buffer is shared between two streams; what the branch reads from the main part stays alive until the branch has ended, and the frees of
  tensors the branch reads wait until after the join (otherwise the caching allocator could hand the memory to the main stream while the side
  stream still reads it).
* A plan is only used if its eager run is bit-equal to the traced run (twice, on two inputs), a graph only if its first replay is bit-equal
  to the eager run; and a stress test replays eight request shapes in alternation 12,000 times (graph and eager plans, `full`) and 8,000
  times (`graph`), every result compared in raw bits with the plain module: 0 mismatches.

Result (RTX 5070, the 120 requests of the bench set, three passes each; the branch switched off and on in separate processes that
alternate, three pairs; an interleaved comparison of two models in one process gave the same, -4.5% and -6.6%):

| | branch off | branch on | |
|---|---:|---:|---|
| `full` (Triton kernels, graphs) | 4.03 / 4.06 / 4.03 ms | **3.86 / 3.87 / 3.86 ms** | -4.2 to -4.7%; per length 3.1 / 3.2 / 3.9 / 4.6 / 6.4 / 10.3 -> 2.8 / 3.0 / 3.7 / 4.4 / 6.2 / 10.1 |
| `graph` (plain operations, graphs) | 4.73 / 4.74 / 4.76 ms | **4.42 / 4.41 / 4.41 ms** | -6.5 to -7.0%; 3.6 / 3.8 / 4.4 / 5.3 / 6.9 / 10.8 -> 3.3 / 3.5 / 4.2 / 5.0 / 6.8 / 10.8 |

Repeated in the evening of the same day, after the second round was finished (one process holds both variants and alternates them request
by request, six passes over the same 120 requests): `full` 4.04 -> 3.84 ms (**-4.6%**, passes 0.952 to 0.956), `graph` 4.66 -> 4.35 ms
(**-6.6%**, passes 0.933 to 0.936). In the latency study's own protocol (all 4,985 NASA cases, one process per run, three alternating pairs
of branch off / on) the saving shows in the pair that nothing disturbed (4.39 -> 4.17 ms, -4.1% per case; by length 3.64 / 3.73 / 4.02 /
5.32 / 7.79 / 12.29 -> 3.49 / 3.44 / 3.83 / 4.85 / 7.62 / 12.11 ms). The two other pairs read 4.36 -> 4.71 and 4.39 -> 4.53 ms, and
the cause was found afterwards: three wait-and-probe loops of mine that had been stopped in the tool but were still running on the
Windows side ran a GPU and a CPU probe (Simons-25M, 15 to 50 s each) every eight to nine minutes, and the two "on" runs overlapped such a
probe (22:17:49 and 22:19:31, the probes themselves read 45.7 and 18.7 ms), as did the study's eager run at 22:12 to 22:14 (20.2 ms). The
loops were found and stopped at 23:19; every timing taken between 22:00 and 23:19 without pairing is void, and only paired
measurements (the two variants in one process, request by request) and the undisturbed pair above are used. The 4,985 forecasts of the
branch-off and branch-on processes are identical in every bit.

**Independent review.** A separate agent that was only allowed to read the code looked for a way to break this design (hazards between
the two streams, shared workspaces, timing-dependent results, capture and failure paths) and found no race: the order of the partition,
the placement of fork and join, the two arena regions, the deferred frees, views and aliases, the generated kernels (no atomics, no
scratch buffers) and the scans of the head were sound. Its four observations: (1) a graph is accepted when its first replay equals the eager
run of the same request, which is not itself compared with a sequential run; the eager plan is compared with plain PyTorch on two inputs
when it is compiled, so a difference that is systematic cannot pass, but a rare timing race could not be excluded by any single check,
which is why the design review, the stress test and the interleaving test (section 8.6) matter; (2) NVIDIA does not promise identical
cuBLAS bits while several streams are active: every test here gave identical bits, on another GPU the start-up check and the per-shape
checks compare with plain PyTorch, and the branch was first verified on the RTX 5070 only (section 8.7 adds an RTX 4090 and an RTX 5090, 250 cases each); (3) that cuBLASLt keeps a workspace per stream
holds for recent PyTorch versions (2.12.0 here) but was not confirmed in the source; (4) an exception inside the branch could leave work
on the side stream: `_compile` now waits for the streams and points the kernels back at the caller's stream when a plan fails, and the
failure path was tested with an injected failure (section 8.6).

The eager Triton model (kernels launched one by one) does not use it: one launch thread cannot use a second stream, and with the branch
it took about 3% longer (the head's kernels are launched last, after the layers'), so only the graph classes (`full`, `graph`) do.

The saving is about 0.2 ms at every length: the head's kernels are small and hide behind the layers' products, but not entirely (at
256 steps 0.16 of an estimated 0.6 ms of head time; stream priorities, `-1` for the layers or for the head, change nothing). A probe
(a chain of 300 tiny kernels beside a chain of 60 products in one graph) shows the GPU does overlap such branches completely (0.34 ms
hidden behind 1.78 ms), so what is left is contention for the products' multiprocessors, not the platform.

Where a graph request spends its time (256 steps, 3 covariates, 3.75 ms): fill the input 8 us, the call that launches the graph 270 to 340 us
(about 880 nodes), the GPU about 3.36 ms between two events, waiting for it 3.4 ms, the guard 40 us. About 10% is the launch and the
wake-up, which a smaller graph would shrink.

### 8.5 Chains inside the layers on streams of their own (GPU): measured, not kept

The head is not the only chain that could run beside the layers' products: the gate of every attention (`sigmoid(h @ w.T)`, 18 per
forecast) and the group attention's phase (6 per forecast, about 10 small kernels each) need only the normalised input. The tape was
extended to move such chains (tagged one region each) to a stream of their own, forked right after the last item they need and joined
just before the first item that needs them, with the arena planned so that no buffer is shared while they run (bits identical in every
check). Result: **gates slower, phases the same**: replay medians (head branch only / + gates / + phases) 2.18 / 2.06 / 2.07 ms at
64 steps, 3.63 / 4.43 / 3.64 ms at 256 steps, 8.37 / 9.89 / 8.34 ms at 1,024 steps; the GPU time of a replay at 256 steps rose by 0.66 ms.
A probe with two independent products of the layers' shapes in one graph explains why there is nothing to win: on two streams they take
36.0 us against 37.9 us one after the other at 184 rows (17.0 against 21.5 us at 44 rows, 83.6 against 99.4 us at 852 rows), because two
float32 products share the same multiprocessors. Removed again; the verified head branch is what remains.

### 8.6 Checked after these changes (the final code)

`stress_branch.py`, `interleave_check.py` and `fail_path_check.py` in this folder are the scripts of the three checks marked (S), (I) and (F).

| Check | Result |
|---|---|
| parity, 260 requests + 64 batched calls: plain, Triton, `full`, `graph`, entry point (GPU); plain and entry point (CPU, 6 threads) | all 260/260 and 64/64 identical |
| edge cases (GPU: plain, entry point; CPU) | all identical |
| fuzz, 150 random requests (GPU, CPU); head fuzz 300 (GPU) and 120 (CPU); feature fuzz 200 (GPU) | all identical |
| `tape_check`: 40 shapes compiled and replayed | 40/40 identical |
| (S) stress: 12,000 graph replays of `full` and 8,000 of `graph` (8 shapes in alternation), 1,600 eager plans | 0 mismatches |
| (I) forced interleavings: a GPU sleep (0.08, 1 and 4 ms) put into the generated source at four places (the branch starts late, the main part starts late, the branch ends late, the main part ends late), 4 shapes, `full` and `graph`, eager runs and recorded graphs | 480 forecasts, all identical in every raw bit, no graph rejected |
| (F) failure path: the first (branched) plan of three shapes raises after its branch work was enqueued | the fallback plans were built; 18 forecasts including 12 graph replays identical; kernel stream back on the caller's |
| NASA 4,985 cases, branch off and on (two processes of the latency study) | all 4,985 x 9 x 112 quantiles identical in every bit |
| NASA 4,985 / operational 4,330 / `val_add_v5` 3,991 through the entry point (`full`, three calls per case), the graph module (three calls) and the plain module (one call); NASA through the Triton module (three calls) | all 13,306 identical in every raw bit, scores NASA 0.726369 / 0.644473, operational 0.555075 / 0.476398, `val_add_v5` 0.557948 / 0.487481 |

### 8.7 Other GPU types (RTX 4090, RTX 5090 on RunPod) and the `load_model()` tests (2027-01-01 / 02)

Two pods were rented for this (secure cloud; RTX 4090 in EUR-IS-2 at 0.89 USD/h, RTX 5090 in EUR-IS-1 at 1.39 USD/h; torch 2.12.0+cu130 and
Triton 3.7.0 pip-installed as on the desktop; each pod ran 10 to 20 minutes with a hard stop time; both deleted afterwards, about 0.4 USD in
all). On each: `cross_gpu_check.py` (the research code and every implementation of the release folder on the same 250 random NASA cases, and
what each one did), then `load_model_check.py` for both models (below). Medians of one forecast in ms: research code / plain PyTorch /
`triton` / `graph` / `full` for Basin-Tiny and research code / plain PyTorch / `triton` / `full` for Basin-215M; "identical" is the number of
the 250 forecasts that equal the research code's on the same machine in every raw bit:

| GPU | Model | Median ms | Identical to the research code on that GPU |
|---|---|---|---|
| RTX 5070 (local, WSL2) | Basin-Tiny | 25.6 / 15.0 / 10.0 / 4.1 / 3.8 | full 250/250, graph 250/250, triton 250/250, pytorch 250/250 |
| RTX 5070 (local, WSL2) | Basin-215M | 29.4 / 19.7 / 15.7 / 12.6 | full 250/250, triton 250/250, pytorch 250/250 |
| RTX 4090 (RunPod, EUR-IS-2) | Basin-Tiny | 32.2 / 22.3 / 13.7 / 2.6 / 2.1 | full 250/250, graph 250/250, triton 250/250, pytorch 250/250 |
| RTX 4090 (RunPod, EUR-IS-2) | Basin-215M | 41.3 / 26.0 / 15.4 / 5.7 | full 250/250, triton 250/250, pytorch 250/250 |
| RTX 5090 (RunPod, EUR-IS-1) | Basin-Tiny | 20.6 / 14.0 / 8.2 / 2.6 / 2.2 | full 250/250, graph 250/250, triton 250/250, pytorch 250/250 |
| RTX 5090 (RunPod, EUR-IS-1) | Basin-215M | 23.3 / 15.8 / 9.4 / 5.9 | full 250/250, triton 250/250, pytorch 250/250 |

* **Within a card every implementation is the research code's, bit for bit** (250/250 for all of them, 0 graph failures, 0 compile errors,
  0 fallbacks). The second stream in the graphs (section 8.4) therefore ran identically on an Ada (4090) and a Blackwell (5090) card, which
  may choose other cuBLAS kernels than the 5070; this answers the open point of the independent review (observation 2), with the caveat
  that it is 250 cases per card and not the 13,306 of the desktop.
* **Between cards the forecasts differ slightly, plain PyTorch included** (the research code and `pytorch` differ by exactly the same amounts):
  Basin-Tiny 5070 against 4090: 3 of 250 identical, largest difference 0.0011 of the history's standard deviation (median case 1.4e-5); 5070
  against 5090: 11 of 250, largest 0.0011 (median case 1.1e-6). Basin-215M 5070 against 4090: 3 of 250, largest 0.0039; 5070 against 5090: 10 of
  250, largest 0.0004. That is the GPUs' own rounding, not the kernels'.
* `full` needs 2.1 ms (4090) and 2.2 ms (5090) for Basin-Tiny and 5.7 ms and 5.9 ms for Basin-215M (2026-12-27: 5.7 and 6.2 ms). The eager
  and research numbers are the speed of the rented host's CPU (32 threads of an EPYC 7542 for the 4090 pod, 192 threads of an EPYC 9J14 for
  the 5090 pod), so they differ a lot between the pods; the graph versions do not.
* Both pods ran the model from the release folder alone (`import basin_tiny` / `basin_215m` from the folder, as a user does).

**`load_model_check.py`** (new, in this folder; `python load_model_check.py --entry basin_tiny_v2 --release DIR [--device cuda|cpu]`, or
`--entry basin_tiny --code-dir DIR --release DIR` to import only the release folder's own files). For one model on one device it checks:
(1) the default `load_model(path)` picks an implementation, reports what it did not use and why, and its start-up check passed; (2) 32
requests (lengths 1 to 3,000, 0 to 5 covariates, gaps in the history and in the covariates, constant, zero, negative, very large and very
small series, float64 and torch inputs, 1-D and empty covariates) against plain PyTorch loaded beside it, in every raw bit, on the first call
and on the replay (or the same exception class where plain PyTorch raises); (3) the same request twice, and eight shapes in alternation for
three rounds, give the same bits; (4) wrong inputs (2-D context, covariates of the wrong length or rank) raise `ValueError`; (5) every
explicit backend of the device type loads, passes its own start-up check and matches plain PyTorch; (6) `warmup()` works, and three
load / use / delete cycles leave the GPU memory where it was (the first cycle with the start-up check, the later ones with `check=False`).
Results (checks passed / run):

| Where | Basin-Tiny | Basin-215M |
|---|---|---|
| RTX 5070, release folder alone (`full`) | 13/13 | 11/11 |
| RTX 5070, repository code (`full`) | 13/13 | not run |
| RTX 4090 pod, release folder alone (`full`) | 13/13 (repository code 13/13) | 11/11 |
| RTX 5090 pod, release folder alone (`full`) | 13/13 (repository code 13/13) | 11/11 |
| CPU, release folder alone (Basin-Tiny `pytorch`; Basin-215M `pytorch-split`) | 7/7 on the desktop and on both pods | 8/8 on the desktop and the 5090 pod, 9/9 on the 4090 pod |

One finding, not a bug: the explicit backend `pytorch-split` of Basin-215M measures itself when it is loaded and refuses to run unless the
split over two thread teams is at least 1.15 times faster than the whole product (it says "does not pay on this CPU"). On the desktop four
loads in a row in one process passed twice (1.15 or more) and read 1.10 and 1.12 the other two times, so the same call succeeds or refuses from one load to the next
(the bits are the same either way). `load_model(path)` with the default backend falls back to plain PyTorch when it refuses, so a user always
gets a model, just a slower one on some loads; the test accepts the refusal and records it.
