# Basin-Tiny full custom latency (CUDA graph replay)

**Date:** 2026-12-18 · **Branch:** `perf/basin-tiny-kernel-optimization` · **Code:** `src/16_basin_tiny_kernels/basin_tiny_full.py` ·
**Model:** `bn_v13_v11a_safeq_head` (29.62M parameters)

## Summary

One forecast of the full custom version of Basin-Tiny (history in, 9 quantiles of the next 112 steps out, numpy in and numpy out) takes a median of **1.47 ms on the GPU**
over the 120 real requests of the protocol: 2.3 times faster than the Triton version (3.41 ms), 15 times faster than the pure PyTorch version (21.66 ms) and about
23 times faster than the research code the work started from (33.4 ms). The forecasts are **bit for bit the same** as the research code's.

| | GPU (RTX 5070, WSL2, bf16) |
|---|---|
| Median latency per forecast, research code (start of the project) | 33.4 ms |
| Median, pure PyTorch version | 21.66 ms |
| Median, Triton version | 3.41 ms |
| Median, **full custom version** | **1.47 ms** |
| Mean, pure PyTorch → Triton → full custom | 35.2 → 5.1 → 1.55 ms |
| 95th percentile, pure PyTorch → Triton → full custom | 64.7 → 10.1 → 2.26 ms |
| Fastest request | 0.93 ms |
| Paired median ratio full custom / Triton, full custom / pure PyTorch | 0.343, 0.048 |

### Per history length (median, ms)

| History (steps) | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| Pure PyTorch | 61.6 | 62.3 | 20.8 | 21.1 | 21.0 | 21.1 |
| Triton | 8.6 | 8.7 | 2.8 | 2.9 | 3.0 | 3.4 |
| **Full custom** | **1.9** | **2.0** | **1.0** | **1.1** | **1.2** | **1.8** |

A history of 128 steps or fewer takes three model calls (the 2x upsampled passes of the scoring recipe), the others one. Fixed single-request probes (`bench_latency.py --fixed`): 128 steps 2.06 ms, 256 steps 0.97 ms, 1,024 steps 1.28 ms.

## What makes it fast

The Triton version was launch-bound: about 200 kernels per forecast, launched from Python, 2.45 ms of CPU time for 1.04 ms of GPU time. The full custom version records a request once per
shape as a CUDA graph and replays it with one call; four further steps made the replay itself and the host's part shorter. Measured step by step against the Triton version (paired, 120 requests):

| Step | What | Median |
|---|---|---|
| Triton version | 200 launches from Python | 3.37 ms |
| 1 | the whole request (upload, every kernel, end of the request, download) as one graph; the part of the copy/trend head that needs the history only runs beside the 12 layers; the first of the three calls of a short history runs beside the other two | 1.88 ms |
| 2 | the history is read from, and the result written to, page-locked host memory by kernels: no transfer of the copy engine in the graph (on WSL2 each hand-over between the copy engine and the compute engine costs 50 to 100 us) | 1.78 ms |
| 3 | the head forks after the embedding and is recorded after the layers (the graph dispatches what was recorded first first, and a memset inside the embedding's cuBLAS call waited 330 us behind the head's kernels for 1,024-step requests) | 1.49 ms |
| 4 | the host forms the bounds of the guard (25 us of numpy) while the GPU runs instead of after it, and clamps from the page-locked buffer without a copy | 1.47 ms (-1.3%) |
| 5 | the features stage: the second float64 kernel over several programs per row (13 to 25 us -> 2.5 to 10 us), the first with a block that fits the series (5.9 -> 1.6 to 3.7 us) | 1.46 ms (-1.7%) |

For a three-call request of 64 steps the two kinds of concurrency are worth 3,016 us (everything in sequence) → 2,547 us (head beside the layers) → 1,790 us (first call beside the others) of GPU time per replay.

## Where the time goes now

A 256-step request with three covariates replays in about 865 us of GPU time (199 kernels; the GPU's clock runs 4 to 5% slower than the host's, so about 900 us of wall time): features of the history about 50 us (float64 statistics, a float64 `asinh` of 18 us),
embedding MLPs 43 us, the 12 blocks about 750 us (the out-projection + residual + norm kernel 18 x 15 us is the biggest item, then attention 18 x 5.7, the projections 6 to 8 each), the tail
(final norm, decode, mixer, mix) 75 us; the host adds about 80 us (graph launch 20, 12 us until the first kernel starts, 15 us from the end to the return of the wait; the guard in numpy runs under the GPU). Long histories (2,048 steps) are bound by the throughput of the matrix kernels (about 70% of the peak
of `mma.sync`). Details, platform measurements and the experiments that did not help are in `src/16_basin_tiny_kernels/FULL_LOG.md`.

## Verification: the forecasts do not change

| Check | What | Result |
|---|---|---|
| `full_eval.py` | every NASA forecast (4,985) and every validation forecast (3,058), research code against the full custom version, one request at a time | 4,985 of 4,985 and 3,058 of 3,058 identical (nMASE 0.744815, nCRPS 0.667172 from both) |
| `parity.py --batched` | 260 requests and 64 batched calls against stored outputs of the research code | 260 of 260 and 64 of 64 identical |
| `fuzz.py` | whole-model random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, batches, masks) | 3,000 of 3,000 identical on the final commit (seeds 401 to 405; 2,000 more on earlier commits) |
| request sequences of `fuzz.py` replayed with a loop that stops at the first CUDA error | graphs captured, replayed and dropped (about 200 graphs dropped per sequence) | 4 sequences of 500 requests with 192 graphs dropped each: no CUDA error (also with the default allocator) |
| `edge_cases.py` | float64 and strided arrays, 1- and 2-step contexts, all-NaN contexts, infinities, a context over the maximum length | all identical |
| `full_unit.py` | the guard split in two against `guard_np` (4,000 cases); the features stage against that of the Triton module (33 contexts); replays after the buffers of other shapes were freed and the free GPU memory overwritten with NaN; eager requests between replays; graphs dropped and rebuilt; the path without zero copy | all identical |
| capture | the first replay of every graph is compared with the eager run of the same request (a graph that differs is dropped) | built in |

## As released: one model that picks its implementation

Users get one entry point, `basin_tiny.py` (`load_model(path)`, `model.forecast(context, covariates)`), which runs this
graph version on an NVIDIA GPU under Linux / WSL2 and otherwise the Triton or the plain-PyTorch version. At load time it
forecasts six synthetic requests with the chosen version and with the plain-PyTorch pipeline and requires the same bits,
or on another GPU type differences within the tolerance described [below](#on-other-gpu-types-rented-rtx-4090-and-rtx-5090) (else it
moves on to the next version). Measured on 2026-12-19 (RTX 5070, WSL2):

| | torch 2.12.0 (Triton 3.7) | torch 2.14.1 (Triton 3.8) |
|---|---|---|
| Version chosen, load-time check | `full`, passed | `full`, passed |
| `full_eval.py --module basin_tiny.py`: research code against the released model, every case | NASA 4,985 / 4,985, validation 3,058 / 3,058 identical | NASA 4,985 / 4,985, validation 3,058 / 3,058 identical |
| `edge_cases.py`, `fuzz.py` (200 requests), against the research code | all identical | all identical |
| `parity.py` (260 requests) against outputs stored from the research code under torch 2.12 | 260 / 260 identical | differ: the research code itself rounds differently under torch 2.14 (its NASA nMASE 0.744815 → 0.744847) |
| Median time of one forecast, NASA (4,985 cases) | 1.30 ms | 1.39 ms |

So the released model reproduces the research code bit for bit under both torch versions; a newer torch changes the research
code's own last bits, and the released model follows it.

Start-up (`cold_start.py`, fresh processes; "ready" = from `import` to a loaded, checked model):

| | Ready | First request of a new history length | Later requests |
|---|---:|---:|---:|
| First start on a machine (Triton compiles the kernels) | 32–51 s | median 140 ms, up to 2.5 s | 1.3 ms |
| Every later start (Triton keeps the compiled kernels on disk, about 47 MiB) | 4.5–4.9 s | median 62–68 ms, up to 0.17 s | 1.3 ms |

The CUDA graphs cannot be shipped: a graph holds addresses in the memory of the process that recorded it, so it is
recorded on the first request of each shape (`model.warmup(lengths, covariates)` does that up front). The range of the
first start comes from three runs (51 s while a package install ran beside it). Shipping the compiled kernels was tried
and works (first start 11.7 s), but they only fit one GPU architecture and Triton version, so the release does not carry
them.

### On other GPU types: rented RTX 4090 and RTX 5090

`cross_gpu_check.py` (2026-12-19, first rental, both checks still demanding the same bits): 250 random NASA cases forecast
on the RTX 5070 and on a rented RTX 4090 (RunPod secure cloud, EUR-NO-1, driver 595.112.07, compute capability 8.9; same
torch 2.12.0+cu130 and Triton 3.7.0 as the RTX 5070):

| | Result |
|---|---|
| Released model against the research code, both on the RTX 4090 | 250 / 250 identical, bit for bit |
| RTX 4090 against RTX 5070 (released model, and research code alike) | 0 / 250 identical; difference median 0.53%, largest 34% of the history's standard deviation (one value of one case) |
| Scores of the 250 cases | nMASE 0.60653 (RTX 5070), 0.60650 (RTX 4090); nCRPS 0.55305 and 0.55308; a case's MASE changes by a median 0.03% (largest 3.1%) |
| Version used on the RTX 4090 | `full` chosen and its load-time check passed, but the Triton per-shape check failed for 39 of 41 shapes, so those ran the plain-PyTorch forward: median 25.0 ms (`pytorch` alone 23.5 ms) |
| The kernels with the per-shape check switched off | median 1.10 ms; every graph recorded; forecasts differ from the research code on the same RTX 4090 by a median 0.47% of the history's standard deviation (largest 32%), nMASE 0.60648, nCRPS 0.55304 |

So the forecasts are effectively unchanged on another GPU type, but they are bit-identical to the research code only on
the GPU they ran on; and on the RTX 4090 the exact-rounding check kept the fast kernels off. The kernels copy the order
of PyTorch's own GPU sums as found on the RTX 5070 (sm120); on sm89 PyTorch's library sums in another order.

#### The tolerance: fast kernels on other GPU types

Since exact agreement cannot be had across GPU types (plain PyTorch included), both checks (the load-time check of the
whole forecast and the per-shape check of the Triton forward) now accept the kernels where the bits differ but the typical
value agrees to 3 significant digits:

    median |kernels - plain PyTorch| / std(history) <= 5e-3   and   99th percentile <= 5e-2

(`TOLERANCE` in `basin_tiny.py` and `basin_tiny_triton.py`; `load_model(..., tolerance=None)` asks for the same bits only,
`model.exact` reports which happened; the replay of a graph must still repeat its eager run bit for bit). The level comes
from plain PyTorch itself: moved from the RTX 5070 to the RTX 4090 it differs by a median 5e-4 over the 250 cases, per case
up to 7e-3 for short histories (whose three model calls feed a forecast back in), and meets the rule in 244 of the 250
cases. A first try at 1e-3 was too strict: on the RTX 4090 two short-history check requests had medians of 1.7e-3 and
1.3e-3 and two shapes failed, so the model fell back to plain PyTorch (`rtx4090/diag_tolerance_1e-3.log`).

`tolerance_test.py` adds perturbations to the forecasts on the RTX 5070 to imitate another GPU type: 1e-5 and 2e-3 of the
history's standard deviation are accepted, 2e-2 and 0.1 rejected, a perturbation that changes from call to call is
rejected, and tolerance 0 rejects any. On the RTX 5070 itself nothing changes: every check is exact (41 of 41 shapes),
250 / 250 forecasts identical to before, 1.28 ms.

Second rental (2026-12-19, RTX 4090, RunPod secure cloud EU-CZ-1, driver 595.112.13, torch 2.12.0+cu130, Triton 3.7.0),
`cross_gpu_check.py check` with the default tolerance:

| | Result |
|---|---|
| Version chosen, load-time check | `full`; passed within the tolerance (5 of 6 requests differ; largest median 1.7e-3, largest 99th percentile 1.1e-2) |
| Per-shape check | 39 of 41 shapes within the tolerance (largest median 1.3e-3, 99th percentile 1.5e-2), 2 exact, none failed |
| Graphs | 33 recorded, 329 replays, no fallback, no failure |
| Median time of one forecast (100 cases) | **1.16 ms** (was 25.0 ms with the exact-rounding check) |
| Against the research code on the same RTX 4090 | 16 / 250 identical; value difference median 4.0e-4, 99th percentile 1.0e-2 of the history's standard deviation (research code RTX 4090 against RTX 5070: 5.1e-4 and 1.2e-2) |
| Scores of the 250 cases | nMASE 0.60648, nCRPS 0.55304 (RTX 5070: 0.60653, 0.55305); a case's MASE changes by a median 0.02% (largest 2.5%) against the RTX 5070 |

The forecasts are bit for bit those of the earlier run with the per-shape check switched off. Raw results:
`results/basin_tiny_release/rtx4090/` (`check_tol_4090.log`, `tol_4090.npz`).

#### A rented RTX 5090

Same check (2026-12-19, RTX 5090, RunPod secure cloud EUR-NO-1, driver 595.112.13, compute capability 12.0 like the
RTX 5070, torch 2.12.0+cu130, Triton 3.7.0), with nothing changed in the code:

| | Result |
|---|---|
| Version chosen, load-time check | `full`; passed exactly (6 of 6 requests identical to plain PyTorch on the RTX 5090) |
| Per-shape check | 39 of 41 shapes exact, 2 within the tolerance (median 1.5e-3, 99th percentile 1.5e-2), none failed |
| Graphs | 33 recorded, 329 replays, no fallback, no failure |
| Median time of one forecast (100 cases) | **1.02 ms** |
| Against the research code on the same RTX 5090 | 247 / 250 identical; the 3 others are all 64-step histories (value difference median 1.7e-4 to 4.3e-4 of the history's standard deviation, largest single value 0.12) |
| Research code, RTX 5090 against RTX 5070 | 0 / 250 identical (same compute capability, but cuBLAS picks other kernels for a larger GPU); median 4.7e-4, meets the tolerance rule in 245 of 250 cases |
| Scores of the 250 cases | nMASE 0.60648, nCRPS 0.55307 (research code on the RTX 5090: 0.60647, 0.55308; RTX 5070: 0.60653, 0.55305); a case's MASE changes by a median 0.02% (largest 2.7%) against the RTX 5070 |

The three differing cases move by the same amount when only the research code is moved from the RTX 5070 to the RTX 5090
(and by up to twice as much when it is moved to the RTX 4090), so they show GPU rounding fed back through the three model
calls of a short history, not a kernel fault. Raw results: `results/basin_tiny_release/rtx5090/` (`check_tol_5090.log`,
`tol_5090.npz`).

Two RunPod community-cloud RTX 5090 hosts tried first were unusable: on one the CUDA driver did not start (`cuInit`
returned 999, "unknown error", although `nvidia-smi` saw the card), the other could not reach Docker Hub (DNS failure) and
never started its container. Together with the two broken community RTX 4090 hosts of the first rental, none of four
community hosts worked; all three secure-cloud rentals did.

## Reproduce

```bash
python src/16_basin_tiny_kernels/make_release.py
python src/16_basin_tiny_kernels/cross_gpu_check.py make     # reference machine; `check` on the other one
python src/16_basin_tiny_kernels/tolerance_test.py
python src/16_basin_tiny_kernels/cold_start.py
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny.py
python src/16_basin_tiny_kernels/bench_latency.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --ref HEAD --ref-file src/16_basin_tiny_kernels/basin_tiny_triton.py --passes 15
python src/16_basin_tiny_kernels/parity.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py --batched
python src/16_basin_tiny_kernels/full_eval.py --device cuda --module src/16_basin_tiny_kernels/basin_tiny_full.py
python src/16_basin_tiny_kernels/full_unit.py
python src/16_basin_tiny_kernels/graph_timeline.py --length 256 --covariates 3
python src/16_basin_tiny_kernels/graph_cost.py
```

```python
import basin_tiny_full as full

model = full.load_model(checkpoint_path, torch.device("cuda"))
quantiles = full.forecast_one(
    model, torch.device("cuda"), history, covariates
)  # (9, 112), guarded by the history
```

## Caveats

* Numbers are for this machine (RTX 5070 in WSL2, torch 2.12.0+cu130, triton 3.7.0); the gain of zero copy and of the concurrency depends on the driver stack and the GPU.
* The first request of a shape runs eagerly and records the graph (median 71 ms for the 35 shapes of the benchmark set); the graphs of up to 64 shapes are kept (about 556 MiB of GPU memory for the benchmark set); `model.clear_graphs()` drops them.
* Bit-identity is that of the Triton version (a graph replays its kernels on the same buffers). It is verified on one GPU (RTX 5070, sm120) under torch 2.12 and 2.14; on another GPU the load-time check of `basin_tiny.py`, the per-shape self-check of the Triton version and the check of every capture decide what runs.
* One model object per thread. `basin_tiny_full.py` needs `basin_tiny_triton.py` and `basin_tiny_pytorch.py`.
