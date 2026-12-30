# Basin-215M pure-PyTorch latency

**Date:** 2026-12-27 · **Branch:** `perf/basin-215m-kernel-optimization` · **Code:** `src/19_basin_215m_kernels/` ·
**Model:** `basin_215m_v9_grand/best_head.pt` (214.7M parameters, float32)

## Summary

One forecast of the pure-PyTorch Basin-215M (history in, 9 quantiles of the next 112 steps out) takes **24.4 ms on the GPU** (median
over 120 real requests, RTX 5070, float32), against **34.5 ms** for the research code the stage started from: **30% less time (1.43x
faster)**. The forecasts are **bit for bit the same** as the research code's, on the GPU and on the CPU, and the code uses nothing but
eager PyTorch (no `torch.compile`, no CUDA graphs, no custom kernels).

| | GPU (RTX 5070, float32) |
|---|---|
| Median latency per forecast, research code | 34.5 ms |
| Median latency per forecast, this module | **24.3 ms and 24.5 ms** (two runs) |
| Mean, before → after | 39.3 → 30.1 ms |
| 95th percentile, before → after | 70.0 → 64.1 ms |
| Paired median ratio after / before (interleaved, 12 passes) | **0.697 (-30.3%)**, every pass between 0.685 and 0.705 |
| Basin-Tiny pure PyTorch, same chain of runs | 22.6 ms and 22.1 ms |
| Launching ATen operations per forecast (256 steps, 3 covariates) | 2,458 → 1,531 |
| CUDA kernels per forecast (same request) | 2,646 → 1,640 |

**How it was measured.** A clean speed test: the PC was otherwise idle for the whole chain of runs (Windows CPU 4 to 5% in total,
nothing else on the GPU, WSL freshly started; the GPU ran at 2.76 to 2.91 GHz of its 3.09 GHz maximum, 45 to 71 degrees). In order: the
paired A/B of module against research code (12 passes), the module alone, Basin-Tiny's pure-PyTorch module (its own
`bench_latency.py`), the research code alone, the module again, Basin-Tiny again; 8 passes of the 120 requests each (960 samples).
"Before" is the research code of `src/18_basin_220m/model_220m.py` run the way the reported scores were produced
(`eval_220m_full.py --no-up128`: one float32 call on the mirror pair, the benchmark's history bound with reach 10).

The machine's speed still drifts between runs (5 to 15% over the day: at the start of this stage's last hour, with the desktop in
use, the same research code took 31.6 ms, the module at the code of that time 22.6 ms and Basin-Tiny 20.5 ms; in a run with the desktop
in use at the final code the research code took 36.8 ms and the module 25.3 ms). The paired, interleaved ratio is the figure that
survives this: 0.714 at the code of the earlier run, 0.689 and 0.697 for the final code in two runs, and the two last commits
together (-1.7% and -0.5% against their predecessors) account for the difference between 0.714 and 0.697.

**Against Basin-Tiny** (pure PyTorch, bf16, 30M parameters; the target was "not more than 10% slower"). In the same chain of runs
Basin-Tiny's pure module took 22.6 and 22.1 ms and the module 24.3 and 24.5 ms: **+9% (+7.7% to +10.7% depending on which two runs are
paired)**, which is at the limit; against the 21.3 ms of the Basin-Tiny log it is the machine that is slower today (Basin-Tiny
22.35 ms), and the ratio is the same. How the two medians come about differs: Basin-Tiny's median is one of its fast requests, because
a history shorter than 256 steps costs it three model calls (63 to 64 ms at 64 and 128 steps against 21 to 22 ms from 256 steps up)
while Basin-215M always makes one call; Basin-Tiny's mean (36.4 and 35.7 ms) and 95th percentile (67.7 and 66.4 ms) are worse than
the module's (30.1 and 64.1 ms). From 256 steps up Basin-Tiny takes 21.4 to 21.9 ms flat, the module 23.6 and 24.5 ms at 256 and
512 steps (+9% and +13%), and 30.8 and 52.6 ms at 1,024 and 2,048 steps, where the float32 matrix products of the 16 wide layers take
over (below).

## What is measured

The protocol of the Basin-Tiny tables: one table (target series plus 0 to 5 covariates) at one forecast origin, a 112-step
probabilistic forecast, numpy in and numpy out, so every host-to-device transfer and the final bound by the history are inside the
timing. Steady state: every request is run twice before timing (constants that depend only on shapes are built then). The figure
is the median over 120 real requests (20 each at 64, 128, 256, 512, 1,024 and 2,048 steps of history; real NASA and validation
series, 0 to 5 covariates mixed in). The recipe is the one behind the reported Basin-215M scores, not a bare model call:

* every request runs as a mirror pair `[+x, -x]` in one batch and the quantiles are combined as `0.5 * (q(+x) - flip(q(-x)))`;
* one model call at every history length (no short-context upsampling: the model has patch size 16, a causal convolution stem and a
  local boundary head, so a history of 64 steps needs no extra calls);
* the forecast is bounded by the history (`guardrails.guard`, **reach 10**, no hold rule);
* a request without covariates carries one masked NaN covariate row.

The architecture document states the bound as 4 times the spread; the evaluation code that produced the published scores uses 10,
and only that reproduces them (batched exactly as `eval_220m_full.py` runs: NASA nMASE 0.712782 with reach 10, 0.718518 with
reach 4; the published value is 0.7128).

### Per history length (median, ms; mean of the two standalone runs of each)

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| GPU, research code | 33.1 | 33.3 | 34.3 | 34.9 | 37.7 | 58.7 |
| **GPU, this module** | **22.4** | **22.7** | **23.6** | **24.5** | **30.8** | **52.6** |
| GPU, Basin-Tiny pure PyTorch (three model calls below 256 steps) | 63.4 | 64.0 | 21.7 | 21.7 | 21.6 | 21.4 |

## Why the GPU is not faster than this

Up to about 256 steps the forecast is **launch-bound**: the GPU is busy 10.8 of 20.3 ms (kernel inventory at 256 steps and 3
covariates, quiet machine) and the CPU needs the 20 ms to issue the 1,640 launches. In WSL2 every launch is a system call: about 70% of the CPU time of a forecast is in
`libc`/`libcuda` (py-spy with native frames), 8% in PyTorch's dispatcher, 3% in the Python interpreter. A launch costs 6.0 us on an
idle GPU, 16 us when the same stream has a long kernel queued, and 24-26 us while large matrix products run, so the 16 layers cost more
per operation than the head. From 512 steps with several covariates on, the float32 matrix products (13-14 TFLOP/s on this GPU) are
the floor: 20.4 ms of GPU time at 512 steps with 5 covariates, 15.3 ms (75%) of it in matrix products (at 256 steps with 3 covariates 7.6
of 10.8 ms, 70%; at 64 steps without covariates 3.5 of 5.7 ms, 62%). They cannot be made faster
without changing the arithmetic (TF32 or bf16 would change the forecasts), and two products cannot be merged (a merged qkv + gate
product differs for 455 of 460 tested row counts). Basin-Tiny runs in bf16 and has none of this.

## What changed, ranked by measured gain

`OPTIMIZATION_LOG.md` has the details, the negative results and the facts about PyTorch and the GPU that decided each step. Ratios
are paired GPU A/B against the research code unless stated; they are not additive.

| Step | Effect |
|---|---|
| Layers: q/k normalised in one call, RoPE on both at once, cached shape constants and attention biases, cross-variate phase once per variate instead of per patch, direct decode of the 9 reported quantiles, page-locked transfers | 2,458 → 1,846 operations, 0.808 |
| Copy/trend head's trend fits: both 3x3 solves in one batched call, linear and quadratic fits stacked | 380 → 173 operations, 0.739 |
| Feature stage, read-out, candidate mix, shared products, interleaved head, leaner phase | 0.725 |
| Pattern lookup poolings in one gather; `cat` of strided slices replaced (31 hidden kernels); calmness / self-check chains; the CPU path; start-up without the random weight draw | 0.714 |
| `rms_norm` copied the strided q/k slice to contiguous memory, and SDPA padded the attention biases on every call (up to 24 + 48 kernels) | -1.7% on top (paired against the previous commit) |
| 18 constant `F.pad` calls as one concatenation with cached blocks (fill + copy → one kernel) | -0.5% on top |
| **Final code** | **0.697** (clean run), 0.689 (earlier run) |

## Verification

All of it on the final code (the committed `basin_215m_pytorch.py`, 74b0b3d), comparing the raw bits of the float32 forecasts (+0.0
and -0.0 count as different):

* `parity.py`: 260 single requests and 64 batched calls identical to the stored research forecasts, **on the GPU and on the CPU
  (6 threads)**;
* `fuzz.py` (random whole-model requests: 2 to 2,600 steps, 0 to 7 covariates, gaps, masks, batches): **1,500 of 1,500** identical
  (seed 31337), 600 of 600 (seed 777); `head_fuzz.py` 300 of 300 and `features_fuzz.py` 200 of 200 random inputs; `edge_cases.py` 15 of
  15 (1- and 2-step histories, all NaN, infinities, constants, over-length, float64, strided input);
* `full_eval.py`, every forecast of the benchmark sets against the research code: **NASA 4,985 of 4,985, operational 4,330 of 4,330,
  validation 3,991 of 3,991 identical in every raw bit**; nMASE / nCRPS NASA 0.712782 / 0.632957 (published: 0.7128), operational
  0.542489 / 0.463087, validation 0.541890 / 0.470757, the same for the research code and the module.

## Outlook: what the next stage can reach (a measurement, not part of this deliverable)

`graph_probe.py` captures the module's request tail (one model call on the mirror pair, the combination of the two halves, the
cumulative maximum) into a CUDA graph and replays it on new data. No code of the module was changed for this: the pure-PyTorch forward
is capturable as it is. Over the 35 (history length, covariates) combinations of the 120-request set, **35 of 35 replays returned
exactly the bits of the eager call**. Request cycle (new data copied in from page-locked memory, replay, result copied out,
synchronised; the numpy preparation and the bound are not in it, 0.2 to 0.4 ms), median over the 120 requests:

| | median | per history length (64 / 128 / 256 / 512 / 1,024 / 2,048) |
|---|---|---|
| eager call, steady state, no transfers | 21.9 ms | 19.1 / 21.8 / 22.7 / 21.4 / 28.6 / 51.3 |
| graph replay | 12.3 ms | 7.6 / 8.7 / 11.4 / 13.4 / 22.1 / 42.2 |
| graph request cycle | **12.5 ms** | 7.7 / 8.8 / 11.6 / 13.5 / 22.2 / 42.3 |

The replay is the GPU's own time for the 1,640 kernels (10.8 ms of kernel time at 256 steps and 3 covariates), 70% of which are the
cuBLAS float32 matrix products that a Triton kernel can only replace if it reproduces their accumulation order exactly. Graph replay
therefore removes about half of the latency by itself. Custom Triton kernels for the ~1,400 small kernels (element-wise, norms,
reductions, copies: 2.5 ms of the 10.8 ms) also cut the launches themselves, which matters without graphs. A graph is tied to a shape (history length in patches and number of series), so a shipped version needs a graph cache
and a policy for the many shapes of real requests.

## Reproduce

```bash
python src/19_basin_215m_kernels/make_oracle.py --device cuda            # once (WSL)
python src/19_basin_215m_kernels/parity.py --device cuda --batched
python src/19_basin_215m_kernels/fuzz.py --device cuda --n 1500
python src/19_basin_215m_kernels/bench_latency.py --device cuda --ref-module src/19_basin_215m_kernels/research.py
python src/19_basin_215m_kernels/full_eval.py --device cuda --sets nasa ops val5 --reproduce
python src/19_basin_215m_kernels/graph_probe.py --bench-set
```

## Caveats

* The speed-up is on the GPU. On the CPU (6 threads) the 260 parity requests take 126 s with the research code and 103 to 129 s with the
  module (not timed under controlled conditions): about half a second per forecast with either, the matrix products being the cost.
  The module's CPU path is bit-identical to the research code's, but this stage did not optimise it.
* Numbers are for an RTX 5070 under WSL2, where a kernel launch is expensive; on another GPU or a native Linux machine the launch-bound
  part is smaller and the ranking of the changes can differ. On another GPU type the forecasts differ in the last bits from this
  machine's, for the research code too.
* A model object serves one request at a time (shared page-locked buffers and cached biases).
* The comparison with Basin-Tiny depends on the request set: its median is one of its fast requests (three model calls cost it 63 to
  64 ms for histories below 256 steps), the 215M model always makes one call. Machine drift between runs (5 to 15%) is larger than the
  last changes of this stage, which is why the paired ratio and the same-chain Basin-Tiny figure are the numbers to use.
