# Basin-Tiny pure-PyTorch latency

**Date:** 2026-12-18 · **Branch:** `perf/basin-tiny-kernel-optimization` · **Code:** `src/16_basin_tiny_kernels/` ·
**Model:** `bn_v13_v11a_safeq_head` (29.62M parameters)

## Summary

One forecast of the pure-PyTorch Basin-Tiny (history in, 9 quantiles of the next 112 steps out) now takes
**21.3 ms on the GPU and 70.9 ms on the CPU** (median over 120 real requests), against
33.4 ms and 79.9 ms for the code the optimization started from: **36% less time on the GPU (1.57x faster) and 11% less on the
CPU (1.13x faster)**. The forecasts are **bit-for-bit the same** as the research code's, on all 4,985 NASA benchmark forecasts and all
3,058 validation forecasts, and in every internal tensor of the model that was compared (1,609,911 tensors).

| | GPU (RTX 5070, bf16) | CPU (Ryzen 5 7600X3D, 6 threads, fp32) |
|---|---|---|
| Median latency per forecast, before | 33.4 ms | 79.9 ms |
| Median latency per forecast, after | **21.3 ms** | **70.9 ms** |
| Mean, before → after | 53.2 → 34.4 ms | 83.4 → 74.3 ms |
| 95th percentile, before → after | 98.1 → 63.3 ms | 153.3 → 143.1 ms |
| Paired median ratio after / before | 0.622 (-37.8%) | 0.882 (-11.8%) |

"Before" is the verbatim pure-PyTorch module that the stage started from (commit `80ad4ed`). The medians, means and
percentiles are standalone runs of each module (15 passes on the GPU, 8 on the CPU, 1,800 and 960 samples); the paired ratio is
from a separate run in which the two modules alternate request by request, which cancels drift of the machine.

## What is measured

The protocol of the earlier portable-model table: one table (target series plus 0 to 5 covariates) at one forecast origin, a
112-step probabilistic forecast, CPU numpy in and CPU numpy out, so **every host-to-device transfer and the final bound by the
history are inside the timing**. Steady state: every request is run once before timing (constants that depend only on shapes
are built then). The figure is the median over 120 real requests (20 each at 64, 128, 256, 512, 1,024 and 2,048 steps of
history; real NASA and validation series, 0 to 5 covariates mixed in), 8 to 15 passes each.

The recipe is the one behind the reported Basin-Tiny scores, not a bare model call:

* every request runs as a mirror pair `[+x, -x]` in one batch and the quantiles are combined as `0.5 * (q(+x) - flip(q(-x)))`;
* a history of **128 steps or fewer also runs on a 2x linearly upsampled history** (two more model calls, the second
  conditioned on the first one's forecast) and is blended 50/50, so those requests cost about three model calls;
* the forecast is bounded by the history (reach 4);
* a request without covariates carries one masked NaN covariate row.

The median is therefore the latency of the single-call requests (histories of 256 steps or more); the 64- and 128-step requests
take three calls and show up in the mean and the 95th percentile.

### Per history length (median, ms)

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| GPU before | 94.5 | 95.6 | 32.5 | 32.7 | 32.5 | 32.4 |
| **GPU after** | **60.7** | **61.4** | **20.5** | **20.6** | **20.7** | **20.7** |
| CPU before | 95.2 | 109.7 | 37.0 | 47.2 | 65.6 | 125.7 |
| **CPU after** | **82.2** | **93.8** | **32.2** | **41.2** | **59.3** | **117.7** |

The GPU time does not depend on the length (it is the launches, not the arithmetic); the 64- and 128-step requests take three
model calls. The CPU time grows with the length because there the matrix products are the cost.

Single model call only (no upsampled passes, no history bound; `bench_latency.py --plain`), median over the 120 requests:
GPU 32.5 -> **20.1 ms**, CPU 41.5 -> **36.4 ms**. The architecture document's un-graphed figures (32.3 ms at 128 steps, 33.5 ms
at 256, 33.1 ms at 1,024) are a single model call of the code before (31.4, 32.9 and 33.0 ms in this measurement); the same
measurement now gives 19.7, 20.3 and 20.5 ms.

## Why the GPU is not faster than this (eager PyTorch)

The model is **launch-bound**. One forecast of a 256-step history launches 1,578 CUDA kernels (the research code
launched 2,746) and the GPU spends only about 3.1 ms of the 20.3 ms executing them: it is idle about
85% of the time, waiting for the CPU to issue the next kernel. In WSL2 each launch costs about 6 us of
`cudaLaunchKernel` plus about 6 us of PyTorch dispatch, and a matrix product about 26 us. Two Python threads on two CUDA streams
do not overlap their launches (0.83x and 0.5x measured). So in eager PyTorch the only lever is **fewer operations**, and the
end of that road is the floor measured here; the next stages (Triton kernels, CUDA graph replay) attack the launches
themselves.

Kernels per forecast (256-step history, 3 covariates), from `kernel_inventory.py`: element-wise arithmetic 1,064 (1.80 ms of GPU time), matrix products 109 (0.50 ms), copies, casts and concatenations 219 (0.33 ms), reductions and softmax 123 (0.24 ms), fused attention 18 (0.11 ms), gather / index 19, scans 20, fills 6; 1,578 kernels and 3.10 ms in total, against 2,746 kernels and 4.22 ms before.

On the CPU the time is in the matrix products: `aten::mm` is 52% of the CPU time at 256 steps and 62% at 1,024 steps (about 300
GFLOP/s of fp32 on six cores), so there is little left to gain there without changing the arithmetic.

## What changed, ranked by measured gain

`#` is the entry in `OPTIMIZATION_LOG.md` (details, failures, measurements); each ratio is the paired GPU A/B of that commit against
the one before it, so the figures are not additive: their product is about 0.62, the measured end-to-end ratio is 0.622.

| # | Change | GPU time |
|---|---|---|
| 1 | Time attention and feed-forward layers: weights cast to bf16 once (autocast re-cast ~110 of them per call), no dropout calls, q and k normalised and rotated together, rotate-half sign folded into the sin table | -10.0% |
| 2 | Cross-variate group attention: real and imaginary phase parts in one stacked tensor, layer-independent tables built once per forward, q and k handled together | -8.4% |
| 5 | Trend fits of the copy/trend head on stacked tensors (407 tiny float64 kernels -> ~140), 3x3 solves by cofactors | -6.1% |
| 7 | Copy/trend head: shared casts, coupled-score and mixing stage as tensor operations (the merged 5-candidate read-out of this commit was undone, see below) | -5.2% |
| 4 | Shape-only constants cached, forward for the single forecast origin, one upload per call | -4.1% |
| 15 | bf16 casts fused into the multiply that produces the value (`mul(out=bf16)`, same rounding, one kernel instead of two) | -3.9% |
| 3 | Attention masks built once as the 0 / -inf bf16 bias the fused attention kernel takes (PyTorch otherwise launches 6 extra kernels per attention call) | -3.1% |
| 6 | Pattern lookup: pooled windows by one gather, shared casts | -3.0% |
| 11 | Both trend-fit windows as one batch | -2.2% |
| 10 | Leaner statistics stage, layer `forward` called directly (no `nn.Module.__call__` bookkeeping) | -1.6% |
| 8 | qkv and gate projections as one matrix product (GPU) | -1.0% |
| 18 | Page-locked staging buffers for the upload and download (the pageable upload blocks ~150 us in WSL2), the history bound in numpy | -0.3% to -0.7% |
| 17 | `alpha * v_first` of all layers in one product; validity mask folded into the clock table | -0.2% |
| 9 | CPU only: window matrix by unfold again (a gather is 9x slower on CPU) | CPU -4.0% |
| 14 | **Correction**: two read-out calls instead of one merged call (see "Verification") | +53 kernels (+3%) |

## What did not help (and was dropped)

* `F.rms_norm` (a fused op that would remove 5 kernels at each of 67 norms): differs from the manual chain in 19.3% of the
  elements, so it cannot be used.
* Merged matrix products on CPU (qkv + gate): bit-identical in 192 of 192 random trials, but one batched call differed in one
  value, so the CPU keeps two products.
* `expandable_segments` allocator setting: no difference. Removing autocast (explicit dtypes everywhere): under 1%.
* Two Python threads launching on two streams: slower (0.83x and 0.5x).
* Writing the gate product into the transposed layout (the attention kernel already returns that layout), pinned memory
  round trips measured in isolation (20 us of 140 us), a sign table in the group attention (no operation saved).
* On CPU: gathers (`index_select`, 9x slower than unfold), merged read-outs (the last bit of `exp`/`log` depends on array size).

## Verification: the forecasts do not change

Rule for every commit: the forecast stays **bit-identical** to the research code (`src/15_basin_tiny`) on the GPU (bf16
autocast, WSL2) and on the CPU (fp32; the research code's own CPU output depends on the number of threads, so the module is
compared with the research code at the same thread count, 6 for the full runs, and also checked at 4 and 12 threads;
+0.0 and -0.0 count as equal in the comparisons).

| Check | What | Result |
|---|---|---|
| `parity.py` | 260 requests (real NASA and validation cases plus synthetic edge cases) and 64 batched calls against stored outputs of the research code | 260/260 and 64/64 identical on GPU and on CPU |
| `full_eval.py` | every NASA forecast (4,985) and every validation forecast (3,058), research code against module, one request at a time | GPU: 4,985/4,985 and 3,058/3,058 identical (final code); CPU: 4,985/4,985 and 3,058/3,058 identical (code of the cleanup commit, before the last GPU-only changes; the final code is covered by deep parity on CPU) |
| `deep_parity.py` | the same requests, comparing **internal tensors**: outputs of all 12 blocks and of their attention / feed-forward parts, patch features, embeddings, the copy/trend head's inputs and each of its functions, decode, final forecast | 8,423 of 8,423 requests (parity set, bench set, validation, NASA) identical in all 1,609,911 compared tensors and in the forecast, on GPU **and** on CPU |
| `deep_parity.py --set fuzz fuzzbatch` | random histories (2 to 2,600 steps, 0 to 7 covariates, gaps, huge and tiny scales, variate masks) and batches of 2 to 8 | GPU 600 single + 800 batched requests, CPU 250 + 250: all identical (about 250,000 and 90,000 tensors) |
| `head_fuzz.py` | the copy/trend head alone, random shapes (1 to 20 rows, 1 to 8 variates, 32 to 2,048 steps) incl. wide-dynamic-range data | GPU 6,000 and CPU 2,500 random head calls identical (195,000 and 81,000 tensors); the earlier defective versions fail 17% of them |
| `fuzz.py`, `edge_cases.py` | whole-model fuzz, odd inputs (float64, non-contiguous arrays, 1-step contexts, all-NaN, +-inf) | GPU 1,500 and CPU 400 random requests identical, all edge cases identical on both |

NASA benchmark scores of the single-request protocol, from both implementations: nMASE 0.744815 and nCRPS
0.667172 on the GPU (identical), nMASE 0.744689 and nCRPS 0.667044 on the CPU (identical).

### Three defects found and fixed on the way

The comparison tooling found three places where an optimization had changed the last bits, all of the same family: a
**reduction, scan or matrix product whose tensor shape or memory layout is not the research code's can change the order of
the additions**. Elementwise operations can be merged freely; sums, scans, softmax and matrix products must keep the research
code's shapes.

1. **The merged 5-candidate read-out** (found by the full comparison, 1 validation forecast of 3,058 differed): stacking the
   3 + 2 candidates moves the rows of two float32 sums over the pattern positions in memory, and PyTorch sums rows longer than
   128 values in an order that depends on the row's alignment. Both devices now run two read-outs like the research code.
2. **One `bmm` of batch 2B instead of two of batch B** for the coupled score rows (found by batched deep parity).
3. **One `cumsum` of a stacked (2, rows, steps) tensor instead of two scans** (found by batched deep parity; with
   wide-dynamic-range data 0.04% of the window values changed for large inputs).

Defects 2 and 3 never reached a forecast in the tests, which is why the end-to-end checks had passed; `deep_parity.py` and
`head_fuzz.py` were written to see exactly that kind of difference and now run on every release.

## Reproduce

```bash
# once per device: the research code's outputs on the parity set
python src/16_basin_tiny_kernels/make_oracle.py --device cuda                  # WSL
python src/16_basin_tiny_kernels/make_oracle.py --device cpu --threads 6        # Windows
# latency: new code against the original module of commit 80ad4ed (interleaved, paired)
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --ref 80ad4ed --passes 15
python src/16_basin_tiny_kernels/bench_latency.py --device cpu --threads 6 --ref 80ad4ed --passes 8
# correctness
python src/16_basin_tiny_kernels/parity.py --device cuda --batched                  # and --device cpu --threads 6
python src/16_basin_tiny_kernels/deep_parity.py --device cuda --set parity bench val4 nasa    # and --device cpu --threads 6
python src/16_basin_tiny_kernels/deep_parity.py --device cuda --set fuzz fuzzbatch --n 300 --seed 5
python src/16_basin_tiny_kernels/full_eval.py --device cuda
python src/16_basin_tiny_kernels/head_fuzz.py --device cuda --n 5000
python src/16_basin_tiny_kernels/kernel_inventory.py --device cuda --length 256 --covariates 3
```

## Caveats

* Numbers are for this machine: RTX 5070 in WSL2 (torch 2.12.0+cu130), Ryzen 5 7600X3D on Windows 11 (torch 2.12.0+cpu).
  GPU latency in eager PyTorch is dominated by the CPU's ability to launch kernels, so it depends on the CPU, the driver
  stack (WSL2 launches are slower than native Linux) and the torch version.
* Bit-identity is with the research code run under the same torch/CUDA build and (on CPU) the same thread count; other
  builds can pick other library kernels. Re-create the stored outputs (`make_oracle.py`) after upgrading torch or CUDA.
* Not thread safe (reusable staging buffers and per-shape caches): one model object per thread.
* The medians are for steady state. Start-up on the GPU: the model loads in 2.3 s and the first forecast of a process takes about
  3 s (CUDA context, cuBLAS, kernel loading); a history length not seen before costs 1 to 4 ms extra for the shape-only constants
  and, rarely, 100 to 200 ms when a library kernel is loaded for the first time (a new length at 300 steps, the first
  three-call request). On the CPU the model loads in 0.14 s and the first forecast takes 36 ms.
* Batches: `predict_batch` with 16 requests of the same shape takes 20.2 ms per call (1.26 ms per request), with 64 requests
  34.7 ms (0.54 ms per request), before the history bound; the latency table is for single requests.

## For the Triton and CUDA-graph stages: the numerical contract

Any faster implementation (Triton kernels, CUDA graph replay, a fused custom build) has to reproduce these rounding points to stay
bit-identical. This is a reading of `basin_tiny_pytorch.py` and of the ATen operation sequence of the GPU path (bf16 autocast);
the CPU path is float32 throughout. Re-check it against `layer_tape`-style operation tapes when a stage starts: it is documentation,
the tests are the authority.

**Sizes.** d_model 384, 6 heads of 64, d_ff 992 (SwiGLU up-projection 1,984 wide), 12 layers, every second layer has a
cross-variate (group) attention after the time attention, patch 32, up to 64 context patches, 4 forecast query tokens (128 steps, cut to the 112 of the horizon).
RMSNorm eps 1e-6 everywhere. A forecast request is a batch of rows `R = 2 * V` (the mirror pair times the variates; a univariate
request carries one masked NaN covariate row, so V >= 2 in the layers) and `S = n_enc + 4` tokens. The copy/trend head has its own
structure: 7 leads of 16 steps.

**Residual stream:** float32. Time attention and feed-forward see (R, S, 384); the group attention works on (B, S, V, 384) (a
transposing copy to and from that layout).

**Time attention** (12 layers)
1. `h = x * rsqrt(mean(x^2) + 1e-6) * w_norm`: square, mean over 384 values, add eps, rsqrt, multiply, multiply: six float32
   operations, each rounded on its own; the last multiply writes bf16 (`h_lo`, rounded once).
2. One bf16 matrix product `[q | k | v | gate] = h_lo @ [Wqkv; Wg]^T` (1,536 columns, fp32 accumulation, bf16 result, no bias).
3. q and k (the first 768 columns): `f = fp32(qk)`, `f = bf16(f * rsqrt(mean(f^2) + 1e-6))` (mean over the 64
   values of a head), then `fp32(f) * w_qk` (bf16 times fp32: float32).
4. Partial RoPE on the first 32 of the 64 channels: `x * cos + rot(x) * sin` with the two products and the sum each rounded to float32
   (no FMA); `rot` swaps the two halves of the 32 and the sign of the rotate-half sits in the `sin` table (negation is exact).
   q (not k) is then multiplied by the length scale `clamp(1 + log(n_eff / 64) / log(64), 0.5, 2)` on all 64 channels, in float32;
   q and k are rounded to bf16 last.
5. Layers 1 to 11: `v = bf16(bf16(1 - a) * v) + bf16(a * v_first)`, each product and the sum rounded to bf16, `a = bf16(sigmoid(logit))`
   per head, `v_first` the value of layer 0.
6. `scaled_dot_product_attention(q, k, v, bias)`: bf16, scale 1/8, additive bf16 bias 0 / -inf (structural causal mask and invalid
   patches, the diagonal always allowed), the memory-efficient CUTLASS kernel (`fmha_cutlassF_bf16_aligned_64x64_rf_sm80`), bf16
   output in (R, S, H, 64) memory order.
7. `gated = bf16(attended * bf16(sigmoid(gate)))`; `x = x + bf16(gated @ Wout^T)` (the add in float32).

**Feed-forward** (12 layers): the same norm, bf16 product to 1,984 columns, `bf16(gate * bf16(silu(up)))`, bf16 product back to 384 (no
bias), float32 add.

**Cross-variate attention** (6 layers, V > 1): the SeriesPhase `(cos, sin)` is float32 and outside autocast: `u = einsum(rmsnorm(x_enc),
signal)` over the encoder patches, times the validity mask, running sum over the patches of `u * (cos, sin)(clock)`, divided by the
running count, +1 on the real part, `inv = rsqrt(max(re^2 + im^2, 1e-12))`, `ci = ri * inv`, pairs that are not turned keep (1, 0); a
decoder token takes the phase of its origin's last patch. Then the same projection (bf16, 1,536 columns), q/k norm and rotation (all
64 channels, `rot` of the two halves of 32), bf16 attention over the V variates of one token with a variate-mask bias, gate, output
projection, float32 add.

**Head and decode.** `patch_embed`, `origin_stats_proj` and `head` are ResidualMLPs: `fc2(silu(fc1(x))) + skip(x)` in bf16 with bf16
biases (a contiguous input: the bias is added in the matrix-product epilogue). The final norm is float32; the decode of the 41
quantiles is float32 (`softplus`, reversed `cumsum`); the 9 reported columns (4, 8, ..., 36) go through float64 `sinh(clamp(z, +-12)) *
scale + loc`, are rounded to float32 and made monotone with `cummax`. The two mirror halves are combined as
`0.5 * (q(+x) - flip(q(-x)))`.

**Copy and trend head** (the largest number of kernels, and the place where float64 and sums live): float64 statistics and trend
fits (3x3 solves by cofactors), the pattern lookup in float32 with bf16 matrix products (operands rounded to bf16, bf16 results),
a bf16 `bmm` for the coupling of the variates (batch B each), two analog read-outs of 3 and 2 candidates (softmax over the S = steps + 1
positions, bf16 einsums, float32 sums), a small bf16 MLP that mixes the candidates through a softmax. **Every sum, scan, softmax and
matrix product here must keep the research code's shapes, batch sizes and memory layout** (see "Three defects" above); elementwise
operations may be merged freely.
