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
   (a generator advanced once per layer, from layer 3 on). Bit-safe; measured gain -0.2% on the whole set and -0.7% on the heavy
   requests (paired). It keeps the GPU's lag behind the CPU under 1 ms through the layers (`lag_timeline.py`), but the
   forecast stays CPU-bound, so the time hardly changes.
6. **Hidden launches** (1,729 -> 1,698 CUDA kernels): `torch.cat` of strided 5-D slices is one copy kernel per input (the batched
   concatenation kernel takes contiguous inputs of at most 4 dimensions only), so the RoPE half swap is an `index_select`, the
   recombination of the rotated and the unrotated half writes into the output slice (`torch.add(..., out=)`), and the patch
   channels are one permute-copy before one `cat` (6 kernels -> 2).
7. **Pattern lookup** (`_pattern_distances`, 89 -> 66 operations): the three poolings (spans 1, 4, 16) of the running sums through one
   gather and one subtraction of a stacked `(total, number)` tensor, one comparison for the three thresholds; the span-16
   pooling is also the "level" of the windows and no longer computed twice. The cumulative sums themselves are unchanged.
8. **Small things:** the calmness of the last 16 and 32 steps through one chain, `self_check` built with one stack instead of a fill
   and two copies, a cached zero column, a no-op `clamp_min` of the scale dropped (the scale is a standard deviation above 1e-12 or
   exactly 1).
9. **CPU path** (bit-identical to the research code on the CPU, 6 threads): the boolean attention mask SDPA gets from the research code,
   separate sums in the phase and the trend fits (on the CPU the order of the additions depends on the shape, also for stacks of
   few rows), the research decode of all variates and levels. Everything else (the elementwise merges, the batched solve, the
   stacked channels) is bit-identical on the CPU as well.
10. **Start-up:** the 215M random weights that `nn.Module` construction draws and the checkpoint immediately overwrites are skipped
    (about 4 s); `load_model` takes 6.2 s with the checkpoint in the file cache (3.7 s of it `torch.load`).
11. **Two hidden copies per attention layer** (1,698 -> 1,658 CUDA kernels at 256 steps / 3 covariates, 1,779 -> 1,676 at 300 steps /
    1 covariate; paired -1.7%): (a) `F.rms_norm` copies a strided input to contiguous memory before it normalises; the q/k slice
    of the projection is strided, so the norm now runs on all three parts of the projection (v too, a third more rows, every row
    independent) and the multiplication by the weights reads the q/k part strided. (b) SDPA pads an attention bias whose row
    stride is not a multiple of **8 elements** (a `pad` = fill + copy + allocation, on every call, in every layer): the buffers
    of the time attention (`s + (-s) % 4` columns, e.g. 12 for 64 steps) and of the group attention (`v + (-v) % 4`, i.e. 4 for 2 to 4
    variates) are now padded to a multiple of 8 once.

12. **Constant pads as concatenations** (18 `F.pad` calls: the conv stem and local boundary head, the pattern lookup's
    poolings, the feature stage; 1,658 -> 1,640 CUDA kernels; paired -0.5%): `F.pad` is a fill and a copy (two kernels) plus five
    dispatcher calls; `torch.cat` of a cached block of zeros (or NaN, False) and the input is one kernel. The values are the same
    copies, so the bits cannot differ (the CPU is checked all the same).

## Measured and not kept

* **Merged matrix products** (qkv + gate weights concatenated): not bit-identical (455 of the 460 tested row counts differ).
* **The residual add inside the matrix product** (`x.addmm_(a, W.t())` instead of `x + F.linear(a, W)`, 32 kernels fewer): cuBLAS
  picks another algorithm when it has to read C; 846 of 2,103 tested row counts differ for the 896 <- 896 projection and 1,188 of 2,103
  for the 896 <- 2,560 one (lengths 8 to 271 positions x 2 to 16 series).
* **`F.rms_norm(x, None)` for the phase's `x * rsqrt(mean(x^2) + eps)`** (4 operations per group layer fewer): another reduction order,
  6,354 of 11,376 tested rows identical.
* **Stacked sums beyond the safe region**: differ for lengths 129, 255, 257 and every length above 256, and for more than 15 outputs.
* **Head features first** (issued before the layers while the GPU is idle): +3.6% slower (paired), most at 512 steps and above, where
  the GPU then has nothing to overlap its work with. Head features after the layers (the research order) and interleaved: equal.
* **`F.pad` as `cat` with cached zeros**: saves a few microseconds per call (17 calls), not worth another change.
* **Two CPU threads issuing launches** (the history-only head on a side stream beside the layers): measured with tiny kernels on two
  streams, two threads need 1.78x the time of one thread for twice the launches (same stream: 2.5x), and with matrix products running
  beside them 23.3 ms instead of 20.2 ms (tiny launches alone) or 26.4 ms (sum). The WSL2 driver serialises submissions, so the most one
  could gain is about 12% of the submission time; not worth the cross-stream synchronisation.
* `torch.cat` of strided inputs, `out=` multiplications to avoid the copy of the attention output: the attention kernels already
  return their output in the (seq, heads, dim) layout, so there was no copy to remove.
* Python interpreter time is about 3% of a forecast (py-spy with native frames); about 70% is the kernel-submission path (libc and
  libcuda, i.e. a system call per launch on WSL2), 8-10% the PyTorch dispatcher.

## What the platform does to a launch (WSL2, RTX 5070)

A tiny kernel costs the CPU **6.0 us** to launch on an idle GPU, **16 us** when the same stream has a long kernel queued ahead of
it, and **24-26 us** while large matrix products run (also from another stream). The forecast therefore costs more CPU time per
operation in the 16 layers (their matrix products keep the GPU busy) than in the head (tiny kernels, idle GPU), and the more
covariates, the longer the matrix products and the slower every launch beside them. This is why the median over the benchmark set
(which mixes 0 to 5 covariates) sits above the 21 ms of a 3-covariate, 256-step request. Only fewer launches help; CUDA graphs
(the next stage) take the launches out of the CPU's path altogether.

## Result (final code, RTX 5070, WSL2, float32, 120 requests; clean run on an otherwise idle PC)

| | median | mean | p95 |
|---|---|---|---|
| research code, run the way the scores were made | 34.5 ms (paired run: 35.0) | 39.3 | 70.0 |
| this module | **24.3 ms and 24.5 ms** | 30.1 | 63.9 / 64.3 |
| paired (interleaved, 12 passes) ratio module / research | **0.697** (passes 0.685 to 0.705) | | |
| Basin-Tiny pure PyTorch, same chain of runs | 22.6 ms and 22.1 ms | 36.4 / 35.7 | 67.7 / 66.4 |

Per history length (median, ms; 64 / 128 / 256 / 512 / 1,024 / 2,048): research 33.1 / 33.3 / 34.3 / 34.9 / 37.7 / 58.7; module
22.4 / 22.7 / 23.6 / 24.5 / 30.8 / 52.6; Basin-Tiny 63.4 / 64.0 / 21.7 / 21.7 / 21.6 / 21.4 (three model calls below 256 steps).
Module against Basin-Tiny in the same chain: +9% (+7.7% to +10.7% depending on the pairing). The machine drifts by 5 to 15% between
runs (an hour earlier, with the desktop in use: research 31.6, module 22.6, Basin-Tiny 20.5 ms; in between: 36.8 / 25.3 / 23.0), so only
the ratios are comparable. Launches per forecast (256 steps, 3 covariates): 2,458 -> 1,531 ATen operations, 2,646 -> 1,640 CUDA
kernels. GPU kernel time there: 10.8 ms, of which matrix products 7.6, element-wise 1.5, attention 0.7, norms and reductions 0.6,
copies and gathers 0.3 (at 512 steps / 5 covariates: 20.4 ms, matrix products 15.3).

Paired gains per commit (A/B against the previous commit): e30bd00 0.808 against the research code (first module), 3114f3c 0.725,
960547c 0.714, 60dd827 0.983, 74b0b3d 0.995 (the last two against their predecessor; 0.714 x 0.983 x 0.995 = 0.698, measured clean:
0.697).

## CUDA-graph probe (the next stage; `graph_probe.py`)

The module's request tail captured as it is into a CUDA graph and replayed: 35 of 35 (history length, covariates) combinations of the
bench set return exactly the bits of the eager call. Median over the 120 requests: eager call 21.9 ms (no transfers, steady state),
graph replay 12.3 ms, request cycle with transfers 12.5 ms (per length 64 / 128 / 256 / 512 / 1,024 / 2,048: 7.7 / 8.8 / 11.6 / 13.5 /
22.2 / 42.3). The GPU's own kernel time is the floor of a replay.

## Verification

* `parity.py` (260 requests + 64 batched calls, raw bits), `fuzz.py` (random whole-model requests: lengths 2 to 2,600, 0 to 7
  covariates, gaps, masks, batches), `head_fuzz.py` and `features_fuzz.py` (the head and the feature stage against the research
  functions on random inputs), `edge_cases.py` (1- and 2-step histories, all NaN, infinities, constants, over-length, float64 and
  strided input).
