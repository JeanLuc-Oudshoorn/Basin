# Basin-Tiny Triton latency

**Date:** 2026-12-18 · **Branch:** `perf/basin-tiny-kernel-optimization` · **Code:** `src/16_basin_tiny_kernels/basin_tiny_triton.py` ·
**Model:** `bn_v13_v11a_safeq_head` (29.62M parameters)

## Summary

One forecast of the Triton version of Basin-Tiny (history in, 9 quantiles of the next 112 steps out) takes **3.3 ms on the GPU**
(median over 120 real requests), against 21.4 ms for the pure PyTorch version in the same run and 33.4 ms for the code the
optimization started from: **6.4 times faster than the pure PyTorch version, about 10 times faster than the original**. The forecasts are
**bit-for-bit the same** as the research code's: all 4,985 NASA benchmark forecasts and all 3,058 validation forecasts, thousands of random
requests, tens of thousands of random calls of the copy/trend head, and every layer block on random shapes.

| | GPU (RTX 5070, WSL2, bf16) |
|---|---|
| Median latency per forecast, research code (start of the project) | 33.4 ms |
| Median, pure PyTorch version | 21.4 ms |
| Median, **Triton version** | **3.3 ms** |
| Mean, pure PyTorch → Triton | 34.4 → 5.0 ms |
| 95th percentile, pure PyTorch → Triton | 63.4 → 9.9 ms |
| Paired median ratio Triton / pure PyTorch | 0.140 (-86.0%) |
| CUDA kernels per forecast (256 steps, 3 covariates) | 1,578 → 201 |

The Triton version needs an NVIDIA GPU (Linux or WSL2). On the CPU, and for configurations it was not verified for (one variate, very small or
very large batches, a shape that fails its self-check) it runs the code of the pure PyTorch version.

## What is measured

The same protocol as [the pure PyTorch report](BASIN_TINY_PYTORCH_LATENCY.md): one table (target series plus 0 to 5 covariates) at one forecast
origin, a 112-step probabilistic forecast, numpy in and numpy out, so every host-to-device transfer and the final bound by the history are inside
the timing; steady state (every shape is run once before timing); the figure is the median over 120 real requests (20 each at 64, 128, 256, 512,
1,024 and 2,048 steps), 15 passes. A history of 128 steps or fewer takes three model calls (the 2x upsampled passes of the scoring recipe), the
others one, so the median is the latency of the single-call requests.

### Per history length (median, ms)

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pure PyTorch | 61.0 | 61.7 | 20.6 | 20.6 | 20.7 | 20.8 |
| **Triton** | **8.5** | **8.7** | **2.8** | **2.9** | **2.9** | **3.1** |

Fixed-length probes (single history, 3 covariates, `bench_latency.py --fixed`): 128 steps 7.7 ms, 256 steps 2.6 ms, 1,024 steps 2.7 ms.

## Where the time goes now

The forecast is still **launch-bound**. For a 256-step history with 3 covariates the forward takes 2.45 ms of CPU time, of which about 0.87 ms are
the 12 layers, 1.16 ms the copy/trend head and 0.33 ms features, embeddings and masks; the GPU executes kernels for only about 1.0 ms of it.
There are 129 Triton kernels and 72 PyTorch / cuBLAS kernels per forecast. Measured on this machine (WSL2):

* a Triton launch costs 5.5 to 8 us of CPU time (raw pointers instead of tensors: 5.5 us), a PyTorch call 6 to 8 us, a cuBLAS-backed call (`linear`, `bmm`)
  12 to 16 us, the memory-efficient attention about 11 us;
* two dependent tiny kernels are 3 us apart on the GPU; the 12-layer loop costs about 8.5 us per kernel whatever the kernel does.

What did not move the median for that reason: replaying the layer launches from a prebuilt list (1.065 ms against 1.078 ms for 12 layers), tile shapes
tuned per row count (kernel time down by up to 40% at 300 rows, median -0.1%), programmatic dependent launch (+0.1%), launching from two threads (0.55x).
What did: fewer kernels (fusing the q/k preparation into the projection, the residual add and norm into the out-projection, the float32 phase product into
the norm kernel) and fewer PyTorch calls (scratch buffers kept between forwards, the prelude, the decode, the read-out cache, the end of the request).
The next lever is CUDA-graph replay, which removes most of the per-launch cost (stage 3).

## What changed, ranked by measured gain

`#` is the entry in `src/16_basin_tiny_kernels/TRITON_LOG.md` (details, traps, measurements); each effect is the paired A/B of that commit against the one
before it, so the figures are not additive.

| # | Change | Effect |
|---|---|---|
| 1-3 | Layers as Triton kernels: time attention, feed-forward, group attention; small layer kernels with a per-shape plan | 20.8 → about 11 ms (-46% at step 3) |
| 4-10 | The copy/trend head as kernels: trends (177 PyTorch ops → 1 kernel), read-out, z-space, mixing, features, coupling, pattern lookup, self-check, gates | → about 4.7 ms |
| 12 | Decode of the 41 quantiles in one kernel (21 PyTorch ops) | -6.4% |
| 15 | Scratch tensors reused between forwards of a shape (87 allocations → 0) | -6.0% |
| 13 | Prelude (attention bias, length scale, counts, clock table, token matrix: ~20 ops → 2 kernels) | -5.3% |
| 21 | The float32 phase product of the group attention inside the norm kernel (12 launches fewer) | -3.9% |
| 20 | Out-projection with the residual add and the norm (24 launches fewer) | -3.7% |
| 14 | q/k/v preparation in the epilogue of the projection (18 launches fewer) | -3.3% |
| 17, 16, 18 | Origin value and bf16 inputs from neighbouring kernels; decode MLP, state and mixer as calibrated Triton products; read-out cache and merged product | -2.8%, -2.7%, -2.7% |
| 22, 23 | Strided trend inputs (3 copies fewer); the end of the request (combination, running maximum, layout) in one kernel | -0.9% each |
| 19, 24 | Tile shapes per row count (+3% at 1,024 and 2,048 steps); per-shape self-check | ±0% |
| 25, 26 | Two defects found by the random tests (below) | ±0% |

## What did not help (and was dropped)

* Programmatic dependent launch, two launching threads, replaying the launches of the layers from a list, tile tuning for the median (see above).
* Replacing the batched products of the head with a Triton chain of tensor-core steps: it agrees with cuBLAS on every bf16 result and on no float32
  result. The cuBLAS kernels behind them (gemv, wmma 16x16x16, m16n8k8) add in orders that are not known; merging products is exact only for the two
  contractions `first` / `second` of the read-out (630 shapes, used).
* The linear layers with K = 5, 133 and 332 (m16n8k8 instructions, which Triton cannot issue for bf16); float64 `asinh` / `log1p`, softmax and the sums over
  long rows (PyTorch's own order, which depends on the address of the row).

* The out-projection split over the columns plus the norm kernel instead of the fused kernel (bit-identical, 9.8 against 12.6 us at 96 rows, nothing at 288 rows and
  more, one kernel more), larger K tiles for the down projection (nothing from 96 rows up), and prefetching the next kernel's weights into the L2 cache (works, but in
  the forward half of the weights are there already: 1.5% of the kernel time at most).

## What comes next: CUDA graphs

The forward of the Triton module can be captured in a CUDA graph as it is (`graph_probe.py`), and the replay returns the very bits of the eager forward in all 10 shapes
tried. The eager forward takes 2.2 to 2.9 ms; the replay:

| History (steps) | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|
| Replay, ms (2 series, 4 variates) | 1.00 | 1.08 | 1.19 | 1.44 | 1.96 |
| Speed-up over the eager forward | 2.3x | 2.3x | 2.0x | 1.7x | 1.2x |

A replay is limited by the GPU (1.08 ms for 1.02 ms of kernel time at 256 steps), so from there on only the kernels themselves matter: `_k_gate_norm` is a quarter of the
kernel time (18 launches of 13.6 us), then the down projection, the attention, the float64 kernels of the head and the other layer kernels (`kernel_timeline.py`).

## Verification: the forecasts do not change

Rule for every commit: the forecast stays **bit-identical** to the research code on the GPU (bf16 autocast, WSL2). The checks (`src/16_basin_tiny_kernels`,
all with `--module basin_tiny_triton.py`):

| Check | What | Result |
|---|---|---|
| `full_eval.py` | every NASA forecast (4,985) and every validation forecast (3,058), research code against the Triton version, one request at a time | 4,985 of 4,985 and 3,058 of 3,058 identical |
| `parity.py --batched` | 260 requests (real cases and synthetic edge cases) and 64 batched calls against stored outputs of the research code | 260 of 260 and 64 of 64 identical |
| `fuzz.py` | whole-model random requests: 2 to 2,600 steps, 0 to 7 covariates, gaps, scales, batches, variate masks | 4,500 of 4,500 identical on the final commit (seeds 201 to 203; 300 more before every commit, and seeds 31 and 47 on earlier ones) |
| `head_fuzz.py --final-only` | the copy/trend head alone on random inputs: 1 to 20 rows, 1 to 8 variates, 64 to 2,048 steps, wide dynamic range, gaps, variate masks | 96,000 of 96,000 identical (seeds 101 to 116) after the two fixes below; earlier seeds found the two defects |
| `triton_unit.py block block_fuzz` | every layer block (12 per forecast) of real forecasts and of random shapes (1 to 8 rows, 2 to 8 variates, 2 to 64 patches) | 2,064 of 2,064 (48 shapes) and 4,800 of 4,800 (355 random shapes) identical |
| `triton_unit.py` stage tests | each function of the head and the features stage, the decode, the prelude, the exact-order sums (440 configurations) on real inputs and random ones | identical: 172 of 172 calls per function (344 for the read-out), 2,500 random trend cases, 2,500 decode, 1,000 prelude, 1,000 features; sums 440 of 440 configurations |
| `edge_cases.py` | float64 and strided arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the model's maximum length | identical |
| CPU | the Triton module on a CPU model runs the pure code | 260 of 260 identical |

NASA benchmark scores of the single-request protocol, from both implementations: nMASE 0.744815 and nCRPS 0.667172 (identical).

### Defects found by the random tests

Two places where a kernel changed the last bit, both invisible in the 8,043 benchmark forecasts and found only by `head_fuzz.py` (about one call in 10,000):

1. **Float32 division.** Triton compiles `/` on float32 to an approximate division (up to 2 ulp); PyTorch divides exactly. The coupling kernels divided a sum by the
   number of observed values, which is exact when the count is a power of two and one ulp off in a few percent of the other rows. Now `tl.div_rn`.
2. **A single row.** cuBLAS adds a one-row product in another order than a product of two or more rows (a gemv kernel), so the Triton chain over K differed for a
   batch of one row; the calibration compared bf16 results, which hide a different order in all but about one element in 65,000. The calibrations now compare
   float32 accumulators (`mm(out_dtype=float32)`).

Two safety nets came out of this and out of the question what happens on another GPU or cuBLAS version: every Triton product that stands in for a cuBLAS call is
switched on per shape after a float32 comparison with the PyTorch product, and the first forward of every shape is compared bit for bit with the pure PyTorch
forward on two synthetic series (a shape that differs runs the pure code; about 50 ms once per shape, `BasinTinyTriton.self_check`). With a deliberately wrong
kernel rule all 22 shapes seen were rejected and every forecast stayed identical.

## Reproduce

```bash
# in WSL2 / Linux with an NVIDIA GPU, torch and triton; once per device: the research code's outputs on the parity set
python src/16_basin_tiny_kernels/make_oracle.py --device cuda
# latency: Triton against the pure PyTorch version (interleaved, paired)
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --ref HEAD --passes 15
# correctness (every commit: quick_check.sh, about 4 minutes)
bash src/16_basin_tiny_kernels/quick_check.sh
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py
python src/16_basin_tiny_kernels/head_fuzz.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --final-only --n 6000 --seed 1
python src/16_basin_tiny_kernels/fuzz.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_triton.py --n 1500
python src/16_basin_tiny_kernels/triton_unit.py block block_fuzz features_fuzz decode_fuzz prelude --n 100
python src/16_basin_tiny_kernels/kernel_inventory.py --device cuda --length 256 --covariates 3 --module src/16_basin_tiny_kernels/basin_tiny_triton.py
python src/16_basin_tiny_kernels/tune_tiles.py        # tile shapes of the layer kernels for this GPU
```

## Caveats

* Numbers are for this machine: RTX 5070 in WSL2 (torch 2.12.0+cu130, triton 3.7.0). GPU latency is dominated by the CPU's ability to launch kernels, so it
  depends on the CPU, the driver stack (WSL2 launches are slower than native Linux) and the library versions.
* Bit-identity is with the research code run under the same torch / CUDA build. The kernels add up in the order of this GPU's cuBLAS kernels (a measured rule for the
  down projection at 17 to 48 rows, per-shape calibrations for the other products, the self-check for the whole forward); on another GPU or library version these checks
  decide per shape whether the Triton path may be used, and the full evaluation should be repeated.
* Not thread safe: one model object per thread (module-level stream, scratch buffers and calibration state).
* The first forecast of a process loads about 60 compiled kernels (1.5 to 2 s with the Triton cache on disk, much longer on a cold cache); a shape not seen before costs
  about 50 to 100 ms once (plan, scratch buffers, self-check). The scratch buffers of the 120 benchmark requests take about 560 MB of GPU memory.
* `basin_tiny_triton.py` imports `basin_tiny_pytorch.py`; a release needs both files.
