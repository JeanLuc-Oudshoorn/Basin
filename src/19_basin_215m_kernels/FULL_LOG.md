# Graph version (Triton kernels replayed from CUDA graphs): log

Level 3 of the inference code: `basin_215m_full.py`. The plan of `basin_215m_triton.py` (the generated Triton kernels, the cuBLAS and attention calls, about 850 launches per
forecast) is recorded once per request shape as one CUDA graph and replayed with one call. Forecasts stay bit for bit those of plain PyTorch and of the research code.
`basin_215m.py` is the entry point that puts the three levels in one model (below).

## Design

* **One graph per request shape**, keyed by (history length in whole patches, number of variates, "no covariates"). The graph holds the copy of the history from a page-locked host
  buffer to a static device buffer, the whole plan, the mirror combination `0.5 * (q(+x) - flip(q(-x)))`, the cumulative maximum, and the copy of the result into a page-locked
  host buffer. A request fills the host buffer (the mirror pair `[+x, -x]`, left-padded with NaN to whole patches, the very values `predict_batch` stages), replays, waits, and bounds the
  result by the history with `guard_np`.
* **When a graph is recorded.** The first request of a shape runs plain PyTorch (it builds the shape's caches), the second makes and checks the plan (`basin_215m_triton.py`) and then
  records the graph, from the third on the graph replays. The graph builder runs the request eagerly twice on a side stream, records, replays once, and compares the replay with the eager
  run bit for bit; a graph that differs, or a capture that fails, is not used (the shape keeps running the Triton version, and is retried once).
* **Static memory.** The results of the fused kernels live in one shared arena (`tape.ARENA`), which makes their addresses fixed; the arena starts at 128 MB (the plans of the largest histories
  need about 100 MB) and when a plan needs more, every graph is dropped before the buffer is replaced (`ARENA.before_replace`, a list of weak references to `clear_graphs`).
  Everything else a graph touches is held by its entry (the plan holds its constants) or comes from the graph's private pool.
* **Cache.** 64 graphs (about 2 to 4 MB of GPU memory each, measured); when the 65th shape arrives all graphs are dropped together and re-recorded as their shapes come back. Never one at a
  time: with the allocator's expandable segments, destroying one graph while others live made later replays fail in Basin-Tiny's tests.
* **One request at a time per process** (the plans share the arena and Triton's stream handle is a module variable).

## Results (RTX 5070, WSL2, torch 2.12.0+cu130, nothing else running)

Standalone, over the 120 real requests of `bench_latency.py` (64 to 2,048 steps of history, 0 to 5 covariates), 8 passes each (`results/basin_215m_kernels/run_timing_5070.sh`):

| Version | median | mean | p95 | min |
|---|---:|---:|---:|---:|
| Plain PyTorch (`basin_215m_pytorch.py`) | 22.27 ms | 27.69 | 59.32 | 18.69 |
| Triton kernels (`basin_215m_triton.py`) | 15.99 ms | 22.00 | 54.85 | 11.52 |
| **Triton kernels + CUDA graphs (`basin_215m_full.py`)**, run A / run B | **10.91 / 10.85 ms** | 17.31 / 17.27 | 52.25 / 52.10 | 5.54 / 5.53 |

Paired and interleaved against plain PyTorch (10 passes): graph / plain = **0.520** (passes 0.509 to 0.530), 10.77 against 22.67 ms. By history length (median, ms):

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| Plain PyTorch | 20.2 | 20.9 | 21.6 | 22.3 | 28.1 | 49.0 |
| Triton kernels | 13.1 | 13.8 | 14.7 | 17.1 | 24.0 | 44.8 |
| **Triton kernels + CUDA graphs** | **7.2** | **7.6** | **10.1** | **13.2** | **20.2** | **41.4** |

Median over the 4,985 NASA cases (`cross_gpu_check.py check --skip-research`, 3 passes, the last one timed): 22.5 ms plain PyTorch, 17.0 ms Triton kernels, **13.0 ms** graphs (37 plans, 37 graphs, 14,905 replays, 0 fallbacks);
over 250 random NASA cases (with the research code): 31.9, 22.0, 16.5 and **12.8 ms**. CPU (6 threads, 120 requests, plain PyTorch, float32): 254 ms.

One shape at a time (`graph_shapes.py`: eager replay of the plan against its graph, median of 10 requests; the 35 distinct shapes of the bench set: median 15.1 -> 10.8 ms):

| Padded history / variates (covariates + 1) | eager Triton plan | graph |
|---|---:|---:|
| 64 / 2 | 11.3 ms | 5.5 ms |
| 128 / 4 | 11.9 | 8.0 |
| 256 / 4 | 15.0 | 10.8 |
| 512 / 6 | 23.9 | 20.1 |
| 1,024 / 4 | 28.0 | 24.3 |
| 2,048 / 6 | 63.6 | 60.5 |

The graph removes the launch cost: 5.8 ms of 11.3 at the shortest shape, 3 ms of 63.6 at the longest (where the GPU has been the bottleneck all along).


## Where the GPU spends a replay

Kernel timeline of a graph replay (`torch.profiler`, replays back to back; `graph_timeline.py`, 64 / 0 and 1,024 / 3 are the two shapes whose replays came out cleanly):

| History / covariates | GPU operations per replay | GPU time | cuBLAS matrix products | attention | generated Triton kernels | norms, sums, scans, other ATen | idle between kernels |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 / 0 | 946 | 5.2 ms | 68% | 8% | 9% (232 kernels, 2.1 us each) | 15% | 0.45 ms (8%) |
| 1,024 / 3 | 968 | 24.5 ms | 75% | 10% | 7% | 8% | 0.5 ms (2%) |

The 130 matrix products (qkv, gate, out-projection, w12, w3 of 16 layers, the group attentions, the head and boundary MLPs) are cuBLAS SIMT kernels (`cutlass_80_simt_sgemm_128x64`, `64x64`,
`256x128`, and `magma_sgemmEx` for some shapes of the long histories) at 10 of the card's 31 TFLOP/s, and with a few rows per matrix they are limited by reading the 860 MB of weights
(1.3 ms at the card's 672 GB/s; a replay at 64 steps spends 3.95 ms in them). They cannot be replaced without changing the bits: a Triton float32 product matched cuBLAS for some shapes only and
was 1.5 to 2.3 times slower (`triton_gemm_probe.py`), and cuBLAS picks split-K, tile sizes and kernels per shape.

Host side of a request, measured against the bare replay (`replay()` + wait): +0.04 ms at 64 / 0 and +0.22 ms at 256 / 3; filling the input takes 1 to 2 us, the guard 8 us; the call of
`graph.replay()` itself takes 0.4 to 0.7 ms of CPU time (about 950 nodes) but runs ahead of the GPU.

## Tried and rejected

* **The gate projection on a second stream** (`linear(h, gate_weight)` reads only `h`, like the qkv projection, so it can run beside qkv, the rotation and the attention; 24 attentions):
  bit-identical, but slower: 64 / 0 5.42 -> 6.31 ms, 128 / 2 7.95 -> 8.92, 256 / 3 10.53 -> 10.72, 512 / 3 14.67 -> 16.29, 1,024 / 3 24.47 -> 25.37, 2,048 / 5 60.16 -> 59.35 ms. Every fork and
  join of the graph costs about 35 us (24 of them per forecast), more than the overlap saves.
* **The history-only part of the head on a second stream** (277 of 850 plan items; one fork at the start, a join before the first reader): 64 / 0 5.47 -> 5.14 ms (+6.0%), 128 / 2 +4.4%, 256 / 3 +3.9%,
  512 / 3 +3.1%, 1,024 / 3 -0.3%, 2,048 / 5 +0.6%, but the plan source shows 20 to 26 of these items reading tensors the main stream makes (so a fork edge is missing for them), the
  eager check of one shape failed, and one shape's graph differed from the sequential graph: a data race. Making the dependencies exact would shrink the gain further; dropped. (Needs the arena
  planner to keep side-stream results out of shared slots as well.)
* **TF32 / bf16 matrix products**: the only large lever left (the products are 70 to 85% of the GPU time), but they change the third and fourth digit of the forecasts.

## One model: `basin_215m.py`

Mirrors `basin_tiny.py` (`load_model(path, device=None, backend="auto", check=True)`): reads a release folder (`config.json` with `model_version` + `model.safetensors`) or the `.pt` checkpoint, tries
`full`, `triton`, `pytorch` in that order on a GPU (only `pytorch` on a CPU), and for each runs a start-up check: six synthetic requests (96 to 2,100 steps, 0 to 5 covariates, gaps) through
the implementation four times each (plain PyTorch run, plan + graph, two replays) and through a plain-PyTorch reference model that shares the weights; every forecast must have the same bits.
The implementation must also have used its fast path in the check (a fused plan, a graph replay), otherwise the next one is tried; any exception falls through too. There is no tolerance rule as
in Basin-Tiny: the products and sums are PyTorch's on every GPU, so the bits equal plain PyTorch's on that GPU (RTX 5070, 4090 and 5090 measured). The generated kernels go to
`~/.cache/basin_215m/kernels` (`BASIN_KERNEL_DIR` overrides), Triton's compiled kernels to its own cache; `make_release.py` writes the folder (weights verified tensor by tensor against the
checkpoint, the seven code files, a model card).

## Verification

See `docs/benchmark_results/BASIN_215M_FULL_LATENCY.md` (table of checks) and the commands in `README.md`. In short: parity of the graph module 260 / 260 (three calls each), edge cases, fuzz
300 / 300 and 150 / 150, the entry point's fuzz 150 / 150 and its CPU parity 260 / 260 + 64 / 64, `full_eval.py` of NASA, operational and validation sets through the entry point, and the cross-GPU
check on a rented RTX 4090 and RTX 5090 (250 NASA cases, identical to the research code on each).

## Caveats

* GPU only (an NVIDIA GPU with Triton, Linux or WSL2); elsewhere the model is the plain-PyTorch one. One request at a time per process.
* A new request shape costs: the first request about 33 ms (plain PyTorch), the second about 0.45 s (plan and graph), then the replay; `warmup(lengths, covariates)` does it ahead of time.
* Graphs live in the process (device addresses): nothing to ship.
* Verified on the RTX 5070 (sm120), RTX 4090 (sm89), RTX 5090 (sm120), torch 2.12.0 and Triton 3.7.0; another GPU or version is covered by the checks at load time and per shape, which move to a slower
  implementation instead of changing a bit.


## CPU: large products on two thread teams (`cpu_split.py`, implementation `pytorch-split`)

2026-12-28, on the development desktop (Ryzen 5 7600X3D, 6 cores / 12 threads, WSL2), torch 2.12.0 with MKL 2024.0, 6 torch threads, float32,
one NASA case per call. The question was whether the CPU forecast (plain PyTorch, 262 ms median on the 120-request set, 272 ms on the NASA cases) can
be made faster without changing a bit.

**Where the time goes** (torch profiler, 40 requests): `aten::mm` 84.4%, flash attention 3.8%, every other operation under 3%. The 130 matrix products
run at 400 to 450 GFLOP/s, about half of what six cores can do (about 860 GFLOP/s at 4.5 GHz, 32 FLOP per cycle and core). MKL with one thread per core
does not fill a core: the same products with 12 threads run at 700 to 760 GFLOP/s (816x384x1984: 3,356 us at 6 threads, 1,733 us at 12).

**The thread count is part of the forecast.** The last bits of a forecast depend on the number of threads, the research code's as well as ours: with 1, 2, 3,
4 and 12 threads only 2, 22, 11, 16 and 22 of 40 requests equal the 6-thread forecast bit for bit. The cause is not the matrix products (the bits of MKL's
`linear` were identical at 1 to 12 threads for every shape tried, apart from products with a K of 5 at 1 and 4 threads) but the element-wise functions that use
`exp` (`silu`, `sigmoid`, `softmax`: re-running every operation of real forwards at another thread count with the same inputs found only these): ATen cuts
them into one chunk per thread, and the vectorised body and the scalar tail of a chunk round differently, so the chunk boundaries decide some last bits. What holds is that the module gives the research code's bits at the same number of threads (12 NASA cases each at 12 and at 1
thread: identical; 6 threads: parity and the full evaluations, below). So the thread count of the process must not change, and "use all 12 threads" is not an
exact option (it was 14% faster at the median and 23% on 2,048 steps, with other bits).

**Tried and rejected, all with bits identical to plain PyTorch unless said otherwise:**

| Idea | Result |
|---|---|
| 12 threads for the whole process | 198 ms against 231 ms (median of 40), other bits |
| 12 threads for the products only (`torch.set_num_threads` around each `linear`) | bits identical, but the OpenMP team is resized twice per product: 5.5x slower on Basin-Tiny (381 ms against 69 ms) |
| `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=2000` | 3.0x and 2.4x slower (thread wake-ups cost 50 to 100 us under WSL2) |
| oneDNN matrix products (`torch.ops.mkldnn._linear_pointwise`) | 0.9 to 1.07x of MKL's speed, 90% of the elements differ in the last bit |
| MKL pre-packed weights (`torch.ops.mkl._mkl_linear`), MKL instruction sets (`MKL_ENABLE_INSTRUCTIONS` AVX2, AVX512, AVX512_E1, AVX512_E4) | same bits, no speed-up (+10% on products of 12 to 24 rows only) |
| bf16 autocast on the CPU | 32% faster (152 ms against 224 ms), forecasts differ by 0.75% of the history's standard deviation (median per request), up to 7.8% |

**What does work: a second team for the large products.** The thread count of the process stays what it is (so every element-wise function and
reduction chunks as before), and every product of at least 100 MFLOP is cut in two at a multiple of 64 rows (columns when there are fewer than 256
rows): one half runs on the calling thread, the other on a helper thread that has its own OpenMP team of the same size (the team size is a setting of each
thread), and the halves are written into one output. Two teams of 6 fill the 12 hardware threads. Alone, a product of 816x384x1984 takes 3,191 us and
split 1,762 us (1.81x), 512x1024x4096 10,566 and 6,401 us (1.65x), 128x1024x5120 4,183 and 2,764 us (1.51x); below 100 MFLOP the hand-off to the helper (50 to
100 us) costs as much as it saves (24x384x1984: 160 us against 239 us). The helper is a Python thread; the 50 to 100 us is the wake-up of a thread that waits on a queue.

**Why it is exact.** The bits of a product do not depend on how the rows and columns are divided between threads: 120 random model-like shapes cut at a
multiple of 4 or more rows or columns reproduced the whole product in every bit (cut at arbitrary points 45 of 600 split results differed: a tile that
is cut is computed by another kernel, hence the multiple of 64). The code does not rely on that. The first time a product shape comes up,
the whole product is computed (`F.linear`, which is what is returned), then the split one, and the two are compared bit for bit; the shape is split from then
on only if they were equal (a shape that differs runs whole for good). Bias products, non-contiguous and non-float32 inputs, a second thread that wants the
helper while it is busy, and a failing helper (any exception: the split is given up for the process) all run `F.linear`. The split works only on threads inside
`split.active()` (the forecast functions of the entry point), the entry point's reference models and every other user of PyTorch in the process are not
touched, and `BASIN_CPU_SPLIT=0` turns it off. `load_model(device="cpu")` tries `pytorch-split` first: it times a 512x896x5120 product both ways
(median of three attempts, at least 1.15x faster and the same bits, else plain PyTorch), builds the model, and runs a start-up check of three requests
(128 steps with 2 covariates and gaps, 513 steps with 3, 2,100 steps with 5) against plain PyTorch on the same weights, two calls each (the second one uses
the split) and requires that the split ran. The load takes about 11 s (calibration and check included).

**Result** (1,000 evenly spaced NASA cases, run one after the other on the evening of 2026-12-28, 6 threads, `latency_all.py --config plain` and `--config split`):

| | median | mean | 95th percentile | 64 steps | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain PyTorch | 272.3 ms | 493.9 | 1,835 | 199.5 | 191.7 | 262.2 | 411.9 | 835.5 | 1,578.6 |
| `pytorch-split` | **213.1 ms** | 362.5 | 1,328 | 147.3 | 157.8 | 189.0 | 312.4 | 606.9 | 1,117.1 |
| | -22% | -27% | -28% | -26% | -18% | -28% | -24% | -27% | -29% |

(the morning run of the study gave 268 ms for plain PyTorch: a few percent between days). On the 120 requests of `bench_latency.py`, alternating runs
of the entry point with and without the split: 235.0 and 223.6 ms against 233.4 and 182.0 ms (40 requests, noisy at the short histories, mean 467/445 against 366/345 ms).

**Checked** (entry point on the CPU, 6 threads, `pytorch-split` chosen): `parity.py --batched` 260 of 260 single requests and 64 of 64 batched calls
identical to the research code's stored forecasts; `edge_cases.py --repeat 2` all identical; `fuzz.py --n 120 --repeat 2` 120 of 120; `full_eval.py --repeat 3`
against the live research code on 40 NASA and 40 operational cases (three calls each) identical, scores equal; `cpu_split_test.py` (300 random shapes with and
without bias, 2-D to 4-D inputs, NaN and infinity values, concurrent callers, a failing helper, calibration): all pass.
