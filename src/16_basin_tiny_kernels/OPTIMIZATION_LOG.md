# Optimization log

Started 2026-12-17 21:30 (WEST), branch `perf/basin-tiny-kernel-optimization`. Machine: RTX 5070 (12 GB) in WSL2 for the
GPU, Windows 11 with 6 CPU threads for the CPU. Protocol: `bench_latency.py`, 120 real requests x 5 passes, median
over all samples; paired A/B against the previous commit where a change is judged.

## Baseline (verbatim copy of the research inference path)

| Device | Median | Mean | p95 | Per length (median ms) |
|---|---|---|---|---|
| GPU (bf16) | 34.24 ms | 55.04 | 102.46 | 64: 97.0, 128: 98.4, 256: 33.0, 512: 33.5, 1024: 33.2, 2048: 33.5 |

* 2,746 CUDA kernels per model call (L=256, plain mirror pair); summed kernel time 9.4 ms of about 30 ms: the model is
  launch-bound, so speed comes from fewer operations and less Python, not from faster arithmetic.
* Contexts of 128 steps or fewer take three model calls (about 3x the time).

## Changes

### 1. Time attention and feed-forward layers (kept: GPU -10.0%)

* weights cast to bf16 once (autocast re-cast ~110 of them on every call), the layer input cast once for the qkv and
  gate projections (it was cast twice), no dropout calls, no no-op casts;
* q and k normalised in one pass (one stacked weight), and rotated together: the sign of rotate-half moved into the
  sin table (`(-x) * s == x * (-s)` exactly) which also removes two `neg` per layer;
* sigmoid and `1 - alpha` of the value-residual gate computed once.
* GPU, paired A/B against the baseline commit: ratio 0.900 (per-pass 0.890 to 0.903); bit-identical on 260/260 requests and
  64/64 batched calls on GPU and CPU.

### 2. Cross-variate group attention (kept: GPU -8.4%)

* the SeriesPhase (cos, sin) is built from one stacked tensor (real part and sign-flipped imaginary part), so one product,
  one running sum and one division serve both; the two `where` with ones/zeros became one with a stacked condition and a
  constant fill; the decoder gather and the duplication of the two halves are one `index_select` and one `cat`;
* the pieces that do not depend on the layer (valid-patch mask, its running count, the stacked clock table, the gather
  index, the variate mask for attention) are built once per forward instead of once per layer;
* q and k normalised, rotated and cast together; the layer input cast once; dead branches of the research code removed.
* Found on the way: the phase computation must stay out of autocast (the research code disables it there); inside
  autocast its einsum ran in bf16 and the parity check caught it immediately.
* GPU, paired A/B against commit 1: ratio 0.916 (per pass 0.909 to 0.921); bit-identical on 260/260 requests and
  64/64 batched calls on GPU and CPU.

### 3. Attention masks as ready-made bias (kept: GPU -3.1%)

* Every attention call given a boolean mask silently launched six kernels (scalar fills, two `where`, a cast, a pad and a
  copy) before the one attention kernel. The 0 / -inf bf16 bias with a 16-byte aligned key dimension is the same bias
  PyTorch builds there; it is now built once per forward and the call is one kernel. Same numbers: 600/600 random shape
  trials bit-identical (time attention and group attention shapes) and the full parity set.
* GPU, paired A/B against commit 2: ratio 0.969 (per pass 0.962 to 0.971).
* Measured on the way (WSL2, RTX 5070): CPU cost per operation is about 6.5 to 8 us for a kernel (`cudaLaunchKernel` alone
  5.9 us), 11.6 us for a linear, 0.8 to 1.6 us for a view, and `torch.where(cond, tensor, python_scalar)` costs 14.5 us
  (it uploads the scalar) against 8 us with a tensor: scalar `where` is to be avoided. Two Python threads launching on two
  streams do not overlap their launches here (0.83x with two threads, 0.5x with three), so concurrency is not an option.
