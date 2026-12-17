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
