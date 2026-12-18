# Triton version: optimization log

Second inference version of Basin-Tiny (`basin_tiny_triton.py`): custom Triton kernels that reproduce the forecasts of the
research code, and of `basin_tiny_pytorch.py`, bit for bit. Work started 2026-12-18 06:39 (WEST) on branch
`perf/basin-tiny-kernel-optimization`; machine and protocol as in `OPTIMIZATION_LOG.md` (RTX 5070 12 GB in WSL2, torch
2.12.0+cu130, triton 3.7.0; `bench_latency.py`, 120 real requests x 5 passes, median over all samples, paired A/B against the
previous commit for every change). The Triton version needs an NVIDIA GPU; on CPU, or for configurations it was not
verified for (one variate, very small or very large batches), it runs the code of the pure PyTorch version.

## Result

__RESULT__

## Why the pure version stops where it does, and how this one starts

After the pure PyTorch work the GPU path was launch-bound: 1,578 small kernels per forecast, about 8 ms of kernel time
(a fifth of it useful arithmetic) and the rest idle time between launches. Measured on this machine (WSL2): a Triton or
ATen launch costs 5.5 to 8 us of CPU time, 6 to 15 us for a cuBLAS-backed ATen call (linear, bmm), and two Python
threads launching on two streams are slower than one (0.55x), so the only way to go faster is fewer, larger kernels and
fewer ATen calls, without changing one rounding.

## How the rounding is kept (the rules every kernel follows)

A kernel replaces a group of ATen operations only if it performs the same float operations in the same order. What that took:

* **No fused multiply-add**: kernels are compiled with `enable_fp_fusion=False`; division is `tl.div_rn`, square root `tl.sqrt_rn`,
  `exp`, `log`, `log1p`, `sinh` are the libdevice functions (they equal PyTorch's `expf` etc. for float32; float64 `asinh` and `log1p`
  do not equal them, so those stay ATen calls); float64 constants are read from memory (a Triton literal is float32);
  `tensor / python_scalar` is a multiplication by the float32 reciprocal; under autocast `square`, `log1p`, `exp`, `sum`, `softmax`
  and `cumsum` are float32 operations while the surrounding bf16 operations round at every step.
* **Sums in the order of the CUDA reduce kernel** (`_lsum`, `reduce_config`): rows of 128 or more values are read as vectors of 4,
  the lane count follows the block-size rule (32 lanes for 16 or more outputs, 64 for fewer on the 384-wide rows), each lane keeps
  four interleaved accumulators, the lanes are combined from the far end (16, 8, 4, 2, 1), accumulators start at +0.0 (a sum of only
  -0.0 values is +0.0). Checked on 440 (dtype, row length, outputs) configurations. Rows that start at an address that is not a
  multiple of 16 bytes are summed in an order that depends on that address; those sums stay ATen calls.
* **Matrix products in the order of cuBLAS**: for the shapes of this model a bf16 product accumulates in one chain of 16-wide
  tensor-core steps over K, which `tl.dot` reproduces; for K = 992 and 17 to 48 rows cuBLAS (this GPU, this version) forms eight
  slices of 128 whose bf16-rounded results are added in order (`_splitk_rows`). K = 5, 133 and 332 use another instruction shape
  and stay ATen calls, as do the batched products of the analog read-out and the pattern lookup (float32 outputs show that a
  sequential chain does not reproduce them; the order of those cuBLAS kernels is unknown).
* **Calibration**: every Triton product that replaces a cuBLAS call is switched on per shape, after one comparison with the ATen
  call on random inputs (4 trials, bits of the result, or of the float32 result where a bf16 result would hide a last-bit
  difference). A shape for which another cuBLAS version picks another order falls back by itself. The first forecast of a new
  shape pays about 10 ms for it.
* **Scans**: PyTorch's CUDA `cumsum` over 20 values is a Sklansky network on 32 slots (found with `scan_probe`), which the decode
  kernel unrolls.
* Directly called PyTorch kernels where Triton cannot match them: the memory-efficient attention (`_efficient_attention_forward`,
  bit-identical to `F.scaled_dot_product_attention`), softmax over long rows, the sums over long rows, float64 `cumsum`/`asinh`/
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
| 14 | `7714dea` | q/k/v preparation in the epilogue of the projection (18 launches fewer) | -3% |
| 15 | `978be9d` | scratch tensors reused across forwards of a shape (87 allocations -> 0) | -6.0% |
| 16 | `8dae0b8` | decode MLP, state and mixer output layers as calibrated Triton products | -2.7% |
| 17 | `33a1a02` | origin value in the final-norm kernel, bf16 inputs of the embedding MLPs from the features kernel | -2.8% |
| 18 | `a4cd406` | read-out cache as one kernel, `first` and `second` as one product | -2.7% |

__LATE__

## Tried and rejected

* **Programmatic dependent launch** (`launch_pdl`, `gdc_wait` / `gdc_launch_dependents` in all 45 kernels): paired ratio 1.0007,
  the driver under WSL2 gives no overlap (gaps between dependent kernels stay 3 us with and without).
* **Two launching threads on two streams**: 0.55x for plain launches, 0.37x with an ATen call per launch (GIL hand-offs and the
  driver's submission lock).
* **Replaying the layer loop from a prebuilt list of launches with raw pointers**: 1.065 ms against 1.078 ms for the 12 layers.
  The layers are bound by the GPU's cost per tiny kernel (about 8.5 us including the gap to the next one), not by the CPU, so only
  fewer kernels would help there (the CPU-bound remainder, prelude and head, is where launches cost).
* **Replacing the batched products with a sequential-chain Triton kernel**: it agreed with cuBLAS on every bf16 result of a probe
  (bf16 results hide last-bit differences) but not on any float32 result, so it is not the same arithmetic; `bmm(..., out_dtype=
  float32)` is what showed it. Merging products (one call for two) is exact for `first`/`second` of the read-out (630 shapes) and not
  for the self-check, pattern and mixed-score products.
* **k8 / k4 emulation of the odd-K linear layers** (K = 5, 133, 332): neither matches cuBLAS.
* **float64 `asinh` and `log1p`, softmax and the long-row sums in Triton**: not bit-identical (libdevice) or alignment-dependent.

## Platform measurements

__PLATFORM__

## Verification

__VERIFY__

## Caveats

* The kernels were verified on one GPU (RTX 5070, sm_120), one torch / cuBLAS / Triton version and WSL2. The matrix-product
  orders are properties of that cuBLAS: `_splitk_rows` is a measured rule, and every other Triton product that stands in for a cuBLAS
  call checks itself per shape (see Calibration). A different library may call for the calibration to say no for some shapes, which
  costs speed, not correctness; the full evaluation should be repeated on a new platform.
* `basin_tiny_triton.py` imports `basin_tiny_pytorch.py` (the fallback paths and the shared pipeline); a release needs both files or
  an inlined copy.
* The first forecast of a shape compiles its kernels (about 2 s for the first, cached on disk afterwards) and builds its plan and
  scratch buffers; the arena holds about 560 MB after the 120 benchmark requests.
