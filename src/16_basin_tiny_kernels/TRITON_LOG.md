# Triton version: optimization log

Second inference version of Basin-Tiny (`basin_tiny_triton.py`): custom Triton kernels that reproduce the forecasts of the
research code, and of `basin_tiny_pytorch.py`, bit for bit. Work started 2026-12-18 06:39 (WEST) on branch
`perf/basin-tiny-kernel-optimization`; machine and protocol as in `OPTIMIZATION_LOG.md` (RTX 5070 12 GB in WSL2, torch
2.12.0+cu130, triton 3.7.0; `bench_latency.py`, 120 real requests, median over all samples, paired A/B against the previous commit
for every change). The Triton version needs an NVIDIA GPU; on CPU, or for configurations it was not verified for (one variate,
very small or very large batches, a shape that fails the self-check below), it runs the code of the pure PyTorch version.

## Result

Median latency of one forecast on the GPU (120 real requests, 15 interleaved passes against the pure PyTorch version, commit `17a74d5`):
**3.33 ms** against 21.43 ms, a paired ratio of **0.140** (per-pass ratios 0.139 to 0.141): **6.4 times faster than the pure PyTorch
version and about 10 times faster than the research code the work started from (33.4 ms)**. Mean 34.4 -> 5.0 ms, 95th percentile
63.4 -> 9.9 ms, fastest request 19.0 -> 2.6 ms. The forecasts are bit-for-bit those of the research code (verification below).

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pure PyTorch, median ms | 61.0 | 61.7 | 20.6 | 20.6 | 20.7 | 20.8 |
| **Triton**, median ms | **8.5** | **8.7** | **2.8** | **2.9** | **2.9** | **3.1** |

Histories of 128 steps or fewer take three model calls (the 2x upsampled passes of the scoring recipe), the others one. Fixed single-request
probes: 128 steps 7.7 ms, 256 steps 2.6 ms, 1,024 steps 2.7 ms. A forecast (256 steps, 3 covariates) runs **201 kernels** (129 Triton, 72
ATen / cuBLAS / cutlass; the pure version 1,578) with 1.04 ms of GPU kernel time and 2.45 ms of CPU time spent launching them. GPU memory:
224 MB of weights, 561 MB allocated after 240 requests of mixed shapes (peak 667 MB; the pure version 232 / 337 MB).

## Why the pure version stops where it does

After the pure PyTorch work the GPU path was launch-bound: 1,578 small kernels per forecast, about 3 ms of kernel time and the rest
idle time between launches. Measured on this machine (WSL2): a Triton or ATen launch costs 5.5 to 8 us of CPU time, a cuBLAS-backed
ATen call (linear, bmm) 12 to 16 us, and two Python threads launching on two streams are slower than one (0.55x). So the only way to
go faster is fewer, larger kernels and fewer ATen calls, without changing one rounding. The Triton version has 129 Triton
kernels and 72 ATen / cuBLAS kernels per forecast (256-step history, 3 covariates; the pure version 1,578).

## How the rounding is kept

A kernel replaces a group of ATen operations only if it performs the same float operations in the same order. What that took:

* **No fused multiply-add**: kernels are compiled with `enable_fp_fusion=False`. **Division is `tl.div_rn`**: Triton compiles a
  float32 `/` to the approximate `div.full.f32` (up to 2 ulp), PyTorch divides with IEEE rounding (this was a real defect, found
  by the head fuzz: entry 25). Square root `tl.sqrt_rn`, `exp`, `log`, `log1p`, `sinh` are the libdevice functions (equal to
  PyTorch's for float32; float64 `asinh` and `log1p` are not, so those stay ATen calls); float64 constants are read from memory (a
  Triton literal is float32); `tensor / python_scalar` is a multiplication by the float32 reciprocal; under autocast `square`,
  `log1p`, `exp`, `sum`, `softmax` and `cumsum` are float32 operations while the surrounding bf16 operations round at every step.
* **Sums in the order of the CUDA reduce kernel** (`_lsum`, `reduce_config`): rows of 128 or more values are read as vectors of
  4, the lane count follows the block-size rule (32 lanes for 16 or more outputs, 64 for fewer on the 384-wide rows), each lane
  keeps four interleaved accumulators, the lanes are combined from the far end (16, 8, 4, 2, 1), accumulators start at +0.0 (a sum of
  only -0.0 values is +0.0). Checked on 440 (dtype, row length, outputs) configurations. Rows that start at an address that is not a
  multiple of 16 bytes are summed in an order that depends on that address; those sums stay ATen calls.
* **Matrix products in the order of cuBLAS**: for the shapes of this model a bf16 product accumulates in one chain of 16-wide
  tensor-core steps over K, which `tl.dot` reproduces; for K = 992 and 17 to 48 rows cuBLAS (this GPU, this version) forms eight
  slices of 128 whose bf16-rounded results are added in order (`_splitk_rows`). The float32 phase product (K = 384, 6 outputs) is a
  SIMT sgemm in S slices of 384 / S values, each a sequential chain of fused multiply-adds, the slices added in order, S depending
  on the row count (12 for 17 .. 250 rows, 6 for 257 .. 400, 4 for 640 .. 768); `tl.dot(..., input_precision="ieee")` is exactly
  such a chain. Linear layers with K = 5, 133 and 332 use another instruction shape (m16n8k8), the batched products of the analog
  read-out, the pattern lookup and the coupling run on other cuBLAS kernels (gemv, wmma, m16n8k8) whose order is unknown: they
  stay ATen calls.
* **A bf16 result hides an order difference**: two accumulation orders give the same bf16 output for all but about one element in
  65,000, so probing products with bf16 outputs says "equal" for almost anything. Probe with float32 outputs (`torch.bmm(a, b,
  out_dtype=torch.float32)`; the bf16 result is the rounded float32 one): every candidate that matched in bf16 failed in float32
  (see the rejected list).
* **Calibration**: every Triton product that replaces a cuBLAS call is switched on per shape, after one comparison with the ATen
  call on random inputs (4 trials, bits of the result, float32 where a bf16 result would hide a difference); the slice count of the
  phase product is found the same way. A shape for which another cuBLAS version picks another order falls back by itself.
* **Self-check of every shape** (`BasinTinyTriton.self_check`, on by default): the first forward of a shape (batch, variates,
  patches, variate mask) also runs through the pure PyTorch code on two synthetic series and the results are compared bit for bit;
  a shape that differs runs the pure code from then on. About 50 ms once per shape. With a deliberately wrong split-K rule all 22
  shapes seen were rejected and the forecasts stayed identical to the pure module.
* **Traps found on the way**: (1) Triton rewrites `u + dot(a, b, 0)` into `dot(a, b, u)` (continues the chain of the earlier slices);
  an accumulator that starts from a zero read from memory prevents it. (2) `torch.bmm(out=)` is not an autocast operation, `torch.bmm`
  without `out=` is (bf16): a calibration must call the same form as the model. (3) A tile shape is not guaranteed to leave the bits
  alone: `tune_tiles.py` checks every configuration against the default (zero differences on the 5 layer kernels). (4) PyTorch's CUDA
  `cumsum` over 20 values is a Sklansky network on 32 slots (the decode kernel unrolls it).
* Directly called PyTorch kernels where Triton cannot match them: the memory-efficient attention (`_efficient_attention_forward`,
  bit-identical to `F.scaled_dot_product_attention`), softmax over long rows, the sums over long rows, float64 `cumsum`, `asinh` and
  `log1p`, and the cuBLAS products named above.

## Changes

| # | Commit | What | Median effect |
|---|---|---|---|
| 1 | `8d0e2bd` | time attention and feed-forward layers as kernels | -23% against the pure version |
| 2 | `821e5b7` | group attention (phase, q/k rotation, projections) | -41% |
| 3 | `0922aca` | small layer kernels, per-shape plan (add + norm 2 us, plain projections, split-K-exact down projection) | -46%; GPU kernel time 5.1 -> 1.9 ms |
| 4 | `35676a7` | trend candidates: 177 ATen ops -> 1 kernel (float64, 3x3 solves) | head CPU 6.8 -> 4.9 ms |
| 5 | `0a3363b` | analog read-out masks, windows, weights, outputs | |
| 6 | `32406f4` | z-space of the origin, calmness features | |
| 7 | `b8c0ea4` | mixing of the candidates, decode of the nine reported quantiles | |
| 8 | `10a1dac` | causal per-patch features: 109 ATen ops -> 4 kernels + 3 float64 cumsums | features CPU 1.07 -> 0.15 ms |
| 9 | `6ea7eef` | cross-variate coupling: 85 ATen ops -> 6-9 launches | |
| 10 | `47d73db` | pattern lookup, coupled scores, self-check, gates: ~160 ATen ops -> 25 launches | forecast CPU 4.2 ms at L = 256 |
| 11 | `d42b677` | einsums as the batched products they run as | -0.3 ms |
| 12 | `e86e30b` | decode of the head: 21 ATen ops -> 1 kernel after the linear layers | -6.4% |
| 13 | `7d884de` | prelude: attention bias, length scale, counts, clock table, token matrix: ~20 ATen ops -> 2 kernels | -5.3% |
| 14 | `7714dea` | q/k/v preparation in the epilogue of the projection (18 launches fewer) | -3.3% |
| 15 | `978be9d` | scratch tensors reused across forwards of a shape (87 allocations -> 0) | -6.0% |
| 16 | `8dae0b8` | decode MLP, state and mixer output layers as calibrated Triton products | -2.7% |
| 17 | `33a1a02` | origin value in the final-norm kernel, bf16 inputs of the embedding MLPs from the features kernel | -2.8% |
| 18 | `a4cd406` | read-out cache as one kernel, `first` and `second` as one product | -2.7% |
| 19 | `4f81aeb` | tile shapes of the layer kernels measured per row count (`tune_tiles.py`) | -0.1% (3% at 1,024 and 2,048 steps) |
| 20 | `f4e1f18` | out-projection of the attention layers with residual add and norm (24 launches fewer) | -3.7% |
| 21 | `2abc208` | the float32 phase product inside the norm kernel (12 launches fewer) | -3.9% |
| 22 | `90f6afb` | trend kernel reads strided anchor values, writes its log1p inputs contiguously (3 copies fewer) | -0.9% |
| 23 | `dc5c52d` | end of the single-call request (mirror combination, cummax, layout) in one kernel | -0.9% |
| 24 | `7ba050b` | per-shape self-check against the pure forward | +0.2% (noise) |
| 25 | `ea680e7` | IEEE division in the coupling kernels (a defect found by the head fuzz) | |
| 26 | `17a74d5` | the calibration of the Triton linear layers compares float32 accumulators (a defect found by the head fuzz: one-row products) | |

Each effect is the paired A/B of that commit against the one before it (per-pass ratios within 1% of each other), so the figures are
not additive; the end-to-end paired ratio against the pure version is in the result table. `triton_unit.py` also gained `block_fuzz`
and `features_fuzz` (random shapes), `head_fuzz.py` the `--final-only` mode, `edge_cases.py` and `full_eval.py` the `--module` option,
`bench_latency.py` `--ref-file`; `quick_check.sh` is the gate that ran before every commit.

## Tried and rejected

* **Programmatic dependent launch** (`launch_pdl`, `gdc_wait` / `gdc_launch_dependents` in all 45 kernels): paired ratio 1.0007; the
  driver under WSL2 gives no overlap (the gap between dependent kernels stays 3 us with and without).
* **Two launching threads on two streams**: 0.55x for plain launches, 0.37x with an ATen call per launch (GIL hand-offs and the
  driver's submission lock).
* **Replaying the layer loop from a prebuilt list of launches with raw pointers**: 1.065 ms against 1.078 ms for the 12 layers. The
  layers cost about 8.5 us per kernel here (kernel plus the 3 us gap to the next dependent kernel), so only fewer kernels help
  (entries 14, 20, 21), not cheaper launches or shorter kernels (entry 19).
* **Replacing the batched products with a sequential-chain Triton kernel**: it agreed with cuBLAS on every bf16 result of a probe but
  on no float32 result (see "How the rounding is kept"). The cuBLAS kernels behind them: self-check / pattern (M = 1, K = 160):
  `gemvNSP` and `gemvx`; mixed scores: `gemvx`, `gemv2N`; coupling: wmma 16x16x16 (K a multiple of 16) and the m16n8k8 kernel
  (K - 1); read-out first / second: wmma and the m16n8k8 kernel; read-out base level and mean back (N = 1): `gemvx`, `dot_kernel`.
  Hypotheses tried against the float32 results: sequential and interleaved SIMT sums with 1 to 128 lanes and three lane trees,
  k-chunked chains. Merging products is exact for `first`/`second` (630 shapes, used) and not for the others (self-check: all 315
  shapes differ, pattern 182 of 315, mixed 361 of 1,575).
* **k8 / k4 emulation of the odd-K linear layers** (K = 5, 133, 332): neither matches cuBLAS (and Triton has no m16n8k8 for bf16).
* **float64 `asinh` and `log1p`, softmax and the long-row sums in Triton**: not bit-identical (libdevice) or alignment-dependent.
* **Fusing the feed-forward down projection with the next norm**: the fused kernel (one program per 16 rows, K = 992) would run about
  15 us against 8 + 3 us now; with the per-kernel cost of the layers the saving is about 2 us a layer, not tried.

* **The out-projection split over the columns, followed by the norm kernel** (instead of the fused `_k_gate_norm`, 12.6 us whatever the row
  count): all 72 tile configurations give the same bits, but the best pair (`outproj` + `_k_add_norm`) takes 9.8 us at 96 rows (7.0 + 2.8), 12.2 us at
  288 rows and 15.3 us at 544 rows against 12.6 to 12.8 us, and costs one more kernel (about 2.5 us of gap in the layer loop): no gain. The 7 us of the
  split product is the latency of its K loop (an unrolled K, K tiles of 64 and 128: not better).
* **K tiles of 64 and 128 with a masked tail for the down projection** (K = 992 is 31 x 32; the padded products are +-0.0, and a chain that starts at
  +0.0 never holds -0.0, so the bits cannot change; checked): 4.1 -> 3.6 us at 24 rows, no change from 96 rows up.
* **Prefetching the weights of the next kernel into the L2 cache** (PTX `prefetch.global.L2` issued by `_k_up_swiglu` for the weights of `_k_down`): works
  from Triton and does not touch a bit. With the L2 flushed before each pair, up + down goes from 19.2 to 14.1 us at 48 rows (-27%) and from 19.9 to
  18.1 us at 144 rows (-9%). In the forward the weights are only partly cold (the 51 MB of layer weights are a little more than the 48 MB L2, so a
  forward finds about half of them there: `_k_down` takes 7.3 us in the forward, 4.2 us warm, 10.8 to 13.1 us fully cold), and touching all weights right
  before a forward changed the kernel time by 1.5% (1,022 -> 1,007 us). Not pursued; a lead for the next stage (est. 1 to 3%).

## Evidence for the next stage (CUDA graphs)

`graph_probe.py` captures the forward of the module as it is, without any change to it, and replays it on new data. Every one of the 10 shapes tried (2 series per request, 4 or 6 variates, 128 to 2,048 steps) replays to the very bits of the eager forward; the eager forward takes 2.2 to 2.9 ms, the replay:

| History (steps) | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|
| Eager forward, ms (4 variates) | 2.25 | 2.45 | 2.43 | 2.40 | 2.45 |
| **Graph replay**, ms | **1.00** | **1.08** | **1.19** | **1.44** | **1.96** |
| Speed-up | 2.3x | 2.3x | 2.0x | 1.7x | 1.2x |

Copying the input in, replaying, copying the result out and synchronising adds about 0.1 ms. A replay is GPU-bound: at 256 steps it takes 1.08 ms for 1.02 ms of kernel time, and at 2,048 steps the kernels themselves are the 1.96 ms. So after the graphs only kernel time counts (`kernel_timeline.py`, 256 steps, 4 variates, 196 kernels): `_k_gate_norm` 246 us (18 launches of 13.6 us, 24% of all kernel time), `_k_down` 88, attention 82 (ATen), `_k_phase_u` 70, `_k_qkvg_time` 63, ATen elementwise kernels 51 (float64 `asinh`), `_k_up_swiglu` 48, `_k_add_norm` 39, `_k_trends` 34, `_k_qkvg_group` 31, the k8 cuBLAS linear layers 27. Leads, by size of the estimated gain: the norm after the out-projection moved into the prologue of the kernel that reads it (the fused kernel is latency-bound by 3 programs that each stream the whole 384 x 384 weight matrix; split over the columns the product alone takes 7 us), the single-program float64 kernels of the head (`_k_trends` 34 us, `_k_f2` 16, `_k_f3` 14, `_k_mix` 13, `_k_decode` 12), the L2 prefetch above.

## Platform measurements

Measured on this machine (RTX 5070, WSL2, torch 2.12.0+cu130, triton 3.7.0), the facts that decide what helps:

* **The forward is launch-bound.** CPU time per forecast (256 steps, 3 covariates) 2.45 ms against 1.04 ms of GPU kernel time: layers 0.87 ms,
  features 0.13, patch embedding 0.10, origin statistics 0.07, masks 0.03, final norm 0.03, decode 0.05, the copy/trend head about 1.13 ms (z-space
  0.07, coupling 0.18, pattern and scores 0.19, read-out cache 0.03, read-outs 0.35, self-check and gates 0.10, trends 0.10, state 0.03, mixer 0.09).
  At 1,024 steps the same (2.47 ms): the length changes the kernels, not the launch count.
* **Launch costs**: a Triton launch 5.5 to 8 us of CPU time (6.6 us inside the C launcher, 5.5 us with raw integer pointers), an ATen elementwise
  call 6 to 8 us, a cuBLAS-backed call (`linear`, `bmm`) 12 to 16 us, the memory-efficient attention about 11 us.
* **Dependent tiny kernels** are about 3 us apart on the GPU; the 12-layer loop costs about 8.5 us per kernel whatever the kernel does.
* **Where the GPU time goes** (1.04 ms): `_k_gate_norm` 0.243 ms (18 launches), attention 0.089 ms (18), `_k_qkvg_time` 0.073 ms (12), `_k_phase_u` 0.068
  ms (6), `_k_down` 0.068 ms (12), `_k_up_swiglu` 0.058 ms (12), float64 `asinh` 0.045 ms (4), `_k_add_norm` 0.039 ms (12), `_k_qkvg_group` 0.036 ms (6),
  `_k_trends` 0.034 ms.
* **The 72 non-Triton kernels** come from the ATen calls that cannot be reproduced exactly (calls per forecast): 20 `bmm` (read-out 6, coupling 4,
  pattern 4, the rest of the head 6), 18 memory-efficient attention, 7 `linear` (the K = 5 / 133 / 332 layers of the embeddings), 6 long-row `sum`, 5 `to`,
  4 float64 `cumsum`, 4 float64 `asinh`, 3 `silu`, 2 `softmax`, 2 `add`, 2 `contiguous`, 1 `copy_`.
* **Cold start**: import 0.29 s, model load 0.79 s, first forecast 1.44 s (the Triton kernels come from the on-disk cache; a cold cache compiles
  for much longer). A shape not seen before costs 64 to 182 ms once (plan, scratch buffers, calibrations, the self-check against the pure forward),
  then 2.7 to 3.0 ms; three-call requests (100 steps) 7.9 ms.
* **What the platform ruled out** (see the rejected list): programmatic dependent launch, two launching threads, replaying the layer launches from a list,
  tile shapes beyond the table. All of them left the median where it was; only a CUDA graph replay can remove the per-launch cost.

## Verification

Rule for every commit: the forecast stays **bit-identical** to the research code on the GPU (bf16 autocast, WSL2). Before each commit
`quick_check.sh` ran (parity single and batched, 300 whole-model random requests, 1,200 random head calls, the unit / stage / block / features
tests, about 4 minutes); every defect below was found by a test, not by the benchmark data. The campaign on the final commit
(`17a74d5`, results in `results/basin_tiny_kernels/triton_campaign*.log`):

| Check | What | Result |
|---|---|---|
| `full_eval.py --module` | every NASA forecast (4,985) and every validation forecast (3,058), research code against the Triton version, one request at a time | 4,985 of 4,985 and 3,058 of 3,058 identical (nMASE 0.744815, nCRPS 0.667172 from both implementations) |
| `parity.py --batched` | 260 requests (real cases and synthetic edge cases) and 64 batched calls against stored outputs of the research code | 260/260 and 64/64 identical |
| `fuzz.py` | whole-model random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, scales, batches, variate masks), seeds 201 and 202 (plus 300 per commit, 31 and 47 earlier) | 3,000 of 3,000 identical |
| `head_fuzz.py --final-only` | the copy/trend head alone on random inputs: 1 to 20 rows, 1 to 8 variates, 32 to 2,048 steps, wide dynamic range, gaps, variate masks; seeds 101 to 110 | 60,000 of 60,000 identical (the same test found two defects earlier, below) |
| `triton_unit.py block` / `block_fuzz` | every layer block (12 per forecast) of real forecasts (48 shapes) and of random shapes (1 to 8 rows, 2 to 8 variates, 2 to 64 patches; 355 shapes) | 2,064 of 2,064 and 4,800 of 4,800 identical |
| `triton_unit.py` stage tests | the head's functions (coupling, read-out x3, cache), the features stage, the whole head forward on real inputs; the trend kernel, decode and prelude on random ones; the exact-order sums | 172 of 172 calls each (344 for the read-out); trends 2,500, decode 2,500, prelude 1,000, features 1,000 random cases; sums 440 of 440 configurations |
| `edge_cases.py` | float64 and strided arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the model's maximum length | all identical |
| CPU | the Triton module on a CPU model runs the pure code | 260 of 260 identical |
| self-check | with a deliberately wrong split-K rule | all 22 shapes rejected, 40 of 40 forecasts identical |

### Defects the tests found

Both invisible in the 8,043 benchmark forecasts and in 4,600 earlier random requests; found by `head_fuzz.py` (about one call in 10,000):

1. **Float32 division** (entry 25): Triton's `/` is approximate; the coupling kernels divided by the count of observed values.
2. **One-row products** (entry 26): cuBLAS adds a single row in another order than the chain over K; the calibration compared bf16 results, which hide a
   different order in all but about one element in 65,000. Every Triton linear product now first checks that its float32 accumulators equal cuBLAS's.

The sensitive sweeps behind the second fix (float32 accumulators of the Triton chain against `mm(out_dtype=float32)`): equal for every row count from 2 to
1,024 on all linear shapes of the model; different for one row, and for the down projection exactly at 17 to 48 rows (the split-K rule, whose emulation
agrees with cuBLAS on 194 million random bf16 outputs).

## Caveats

* The kernels were verified on one GPU (RTX 5070, sm_120), one torch / cuBLAS / Triton version and WSL2. The matrix-product orders
  are properties of that cuBLAS: `_splitk_rows` is a measured rule, the other Triton products that stand in for cuBLAS calls check
  themselves per shape (calibration), and the whole forward of every shape is compared with the pure PyTorch forward on first use
  (self-check). A different library may call for the checks to say no for some shapes, which costs speed, not correctness; the full
  evaluation should be repeated on a new platform.
* `basin_tiny_triton.py` imports `basin_tiny_pytorch.py` (the fallback paths and the shared pipeline); a release needs both files or
  an inlined copy. One Python thread at a time (module-level stream, arena and calibration state).
* The first forecast of a shape builds its plan and scratch buffers and runs the self-check (about 50 to 100 ms); the first forecast
  of a process loads about 60 compiled kernels (1.5 to 2 s with the Triton cache on disk, much longer on a cold cache). The scratch
  buffers of the 120 benchmark requests take about 560 MB (the pure version 230 MB).
