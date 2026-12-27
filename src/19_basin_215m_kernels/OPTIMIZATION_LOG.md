# Optimization log: Basin-215M in plain PyTorch

Started 2026-12-27 13:15 (WEST), branch `perf/basin-215m-kernel-optimization` (from `feature/basin-220m-training`). Machine: RTX 5070
(12 GB) in WSL2, torch 2.12.0+cu130, Windows 11 with a Ryzen 5 7600X3D. The model is `basin_215m_v9_grand/best_head.pt`
(214.7M parameters, float32).

## What has to be reproduced

The reported Basin-215M scores come from `src/18_basin_220m/eval_220m_full.py --no-up128`: the research model
(`model_220m.py`) in **float32** (`use_bf16=False`, no autocast), **one** model call per request on the mirror pair
`[+x, -x]` (`infer_v9.predict_v9_batch`, no short-context upsampling), then the benchmark's history bound
(`eval_utils_220m.guarded_all`: **reach 10**, no hold rule). That is the recipe `research.py` runs and the module reproduces, bit for
bit. (The architecture document says the bound is 4 times the spread; the code that produced the published numbers uses 10.)

## Protocol

Same as for Basin-Tiny (`src/16_basin_tiny_kernels`): `bench_latency.py`, the 120 real requests (20 per history length 64 ... 2,048,
0 to 5 covariates mixed in), history in as numpy and forecast out as numpy including every transfer and the guard, steady state
after a warm-up pass, median over all timed requests; paired A/B in one process where a change is judged (the machine's speed
drifts by 5-15% between runs, background load of the desktop included, so only the interleaved ratio means something).
Every change must keep the forecasts identical in **every raw bit** (`parity.py`: 260 requests and 64 batched calls against
the stored research forecasts), plus the unit fuzzers below.

## Baseline

| | median | per length (64 / 128 / 256 / 512 / 1,024 / 2,048) |
|---|---|---|
| research code (verbatim) | 32.6 ms | 30.6 / 31.0 / 32.2 / 33.3 / 35.9 / 54.2 |

2,458 launching ATen operations per forecast (L = 256, 3 covariates), 2,646 CUDA kernels; the GPU is busy 11.8 ms of 30 ms:
launch-bound, as Basin-Tiny was. CPU time by region: the copy/trend head's feature extraction 779 operations (8.1 ms), the 16 time
attention layers 490 (7.9 ms), the 8 cross-variate attention layers 616 including the phase (8.9 ms), the rest 570.

## Facts about this GPU and PyTorch that decided the design

* `F.rms_norm(x, w)` equals `F.rms_norm(x, None) * w` bit for bit (100/100 random trials), so q and k, which have different weights,
  are normalised in one call on the stacked `(.., 2, heads, 64)` slice of the projection and then multiplied by the stacked weights.
* SDPA (mem-efficient kernel) gives the same bits for strided q/k views as for contiguous ones, and for a bias handed in as an aligned
  float tensor (0 / -inf) as for the boolean mask PyTorch converts and pads itself (40/40 shapes): the 6 hidden kernels per call go.
* A matrix product is **not** safe to merge: `F.linear` with the qkv and gate weights concatenated differs from the two products
  for 455 of 460 tested row counts (cuBLAS picks other algorithms for another N). Every product keeps the research code's shapes.
* **Sums can be stacked only inside a measured safe region.** `sum(-1)` over a stack of k rows gives the same bits as the k separate sums
  when the number of outputs stays below 16 and the length is at most 256; lengths 129, 255, 257 and anything above 256 are never safe
  (the reduction tree depends on the alignment of the rows and on the output count). The trend fits (windows of 16 to 128 values)
  therefore use stacked sums for one series pair (2 rows) only, and the research operations for bigger batches.
* Elementwise operations can be merged freely; so can `0/1`-mask products (`(a * m) * c == a * (m * c)`, including the sign of zeros).
* `torch.where(c, tensor, python_scalar)` costs an upload per call; a cached 0-dim device tensor does not.
* The fp32 matrix products of the 16 layers (cuBLAS "magma/cutlass SIMT" kernels, 13-14 TFLOP/s on this GPU) are the GPU's floor: at
  512 steps with 5 covariates they alone take 17 ms. Below about 256 steps the forecast is CPU-bound (the CPU needs ~21 ms to issue
  ~1,600 launches, 8.2 us per `cudaLaunchKernel` in WSL2), above it the GPU is the limit.

## Changes

(In launch counts for L = 256, 3 covariates; each change was checked bit for bit before it was kept.)

1. **Layers.** q/k normalised together, signed-sin RoPE on q and k at once (`rotate_half(x) * sin == cat(x2, x1) * cat(-sin1, sin2)`
   exactly), the time-attention bias built once per forward and handed to SDPA as an aligned float tensor, the cross-variate bias
   cached per shape and variate mask, the cross-variate phase computed once per (series, variate, head) instead of once per patch
   (in the bidirectional frame every patch carries the same rotation), no dropout / no-op casts, cached shape constants,
   pre-cast `alpha` of the value residual. 2,458 -> 1,846 operations; paired against the research code 0.808.
2. **Decode and pipeline.** The 9 reported quantiles of the target variate are decoded directly (the research code also decodes the
   unused base forecast and all variates and selects afterwards); the history is padded on the host and uploaded once from page-locked
   memory; the mirror pair is built in numpy.
3. **Trend fits of the copy/trend head** (`_trends`, 380 -> 173 operations, paired 0.808 -> 0.739): both quadratic 3x3 systems solved
   in one batched call of 20 operations (the research `_solve_3x3_sym` has 52 each; same products and subtractions, `(t0 + t1) + t2`
   for the sums of three), the linear fits of the last 32 and the last W values and their hold-out fits as stacked tensors, the
   moments of the quadratic fit as one stacked sum, one clamp / `where` / asinh chain for the three trend paths. `head_fuzz.py`
   (random series of 16 to 2,048 steps, gaps, scales 1e-9 to 1e9, variate masks) found all of it identical in 2,100 calls.
4. **Feature stage and head glue** (1,629 -> 1,569): the three patch channels computed as one asinh chain, the shared `+1e-12`
   terms computed once, one float cast; the head reuses the patch channel `val_causal` the feature stage already computed; the
   span-16 pooling of the pattern lookup computed once instead of twice; the read-out's masks and moved windows computed once for the
   two read-outs; the four candidate groups of the head clamped and mixed as one tensor; `alpha * v_first` of all layers in one
   product; only the data-dependent columns of the attention bias rewritten per request.
5. **Interleaving.** The head's feature extraction depends on the history only, so it is issued between the transformer layers
   (a generator advanced once per layer): the CPU-heavy, GPU-light launches fill the time the GPU needs for the matrix products.

## Verification

* `parity.py` (260 requests + 64 batched calls, raw bits), `fuzz.py` (random whole-model requests: lengths 2 to 2,600, 0 to 7
  covariates, gaps, masks, batches), `head_fuzz.py` and `features_fuzz.py` (the head and the feature stage against the research
  functions on random inputs), `edge_cases.py` (1- and 2-step histories, all NaN, infinities, constants, over-length, float64 and
  strided input).
