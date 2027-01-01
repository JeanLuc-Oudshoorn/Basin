# Basin-Tiny (29.8M): the time of one forecast, with the research code's exact bits

*Latency study of 2027-01-01, stage 21 ([`src/21_basin_tiny_v2_kernels`](../../src/21_basin_tiny_v2_kernels/); full log with everything that was
tried: [`FULL_LOG.md`](../../src/21_basin_tiny_v2_kernels/FULL_LOG.md)). Machine: Ryzen 5 7600X3D (6 cores, 12 hardware threads; the CPU
runs use 6 threads), RTX 5070, WSL2, float32, one study session with nothing else of ours running.*

Basin-Tiny has the architecture of Basin-215M with 12 layers, `d_model = 384`, 6 heads and `d_ff = 992`, and runs in float32 (its scores are
float32 scores). Four implementations of the same forecast exist, and every forecast of every one of them is the research code's **in
every raw bit** on the device it runs on (all 4,985 NASA, 4,330 operational and 3,991 validation cases compared bit for bit, plus 260 + 64
parity requests, 150 fuzzed requests and the edge cases on the CPU at 1, 6, 8 and 12 threads and on the GPU). One entry point
(`basin_tiny.py`, `load_model(path)`) picks the fastest the machine can run and checks it against plain PyTorch at load time and on every new
request shape.

## Results (all 4,985 NASA cases, one call each, history in and quantiles out, batch size 1)

Median in milliseconds (mean, 95th percentile in brackets), by history length:

| Implementation | all cases | `L = 64` | `L = 128` | `L = 256` | `L = 512` | `L = 1,024` | `L = 2,048` |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU `full`: generated Triton kernels replayed from CUDA graphs | **3.98** (4.9, 11.7) | 3.14 | 3.30 | 3.69 | 4.36 | 6.83 | 11.06 |
| GPU `graph`: plain PyTorch operations replayed from CUDA graphs (no Triton) | **4.44** (5.4, 12.5) | 3.56 | 3.77 | 4.19 | 4.86 | 7.40 | 11.86 |
| GPU `triton`: generated kernels launched one by one | **10.3** (10.8, 14.8) | 10.0 | 10.0 | 10.3 | 10.3 | 10.6 | 14.2 |
| GPU `pytorch`: eager plain PyTorch | **16.6** (16.6, 18.2) | 15.5 | 16.1 | 16.7 | 16.7 | 16.7 | 17.3 |
| CPU `pytorch`: plain PyTorch, 6 threads | **54.1** (82.9, 266) | 37.9 | 39.1 | 49.0 | 72.1 | 128.3 | 249.2 |

Against the research code on the 120 requests of the bench set (every history length equally, 0 to 5 covariates; interleaved, same bits):
plain PyTorch module 16.2 ms against 24.4 ms on the GPU (34% less) and
46.8 ms against 52.1 ms on the CPU (8% less).
The fastest other tiny model, Simons-25M, measured in the same session: 12.8 ms in eager PyTorch on the GPU and 44.2 ms on the CPU; so
Basin-Tiny is 3.2x faster than it with its kernels and 2.9x with plain operations in a graph; in eager PyTorch (0.8x) and on the CPU
(0.8x) Simons-25M is faster. In this session Simons-25M read -4% (GPU) and -8% (CPU) against its numbers of 2026-12-28 (13.4 and 47.9 ms), the day the other models of the README were timed: the machine ran faster (quieter) than on that morning, so compare the ratios to Simons-25M, not the milliseconds of one day against another's.

## Where the time goes

* **GPU.** Eager PyTorch launches about 1,360 kernels one after the other (12.2 us each): it is bound by the CPU. A CUDA graph removes the
  launches; fusing the element-wise work into Triton kernels cuts the kernels of a graph from about 730 to about 450; and the head's
  history-only kernels run on a second stream beside the layers (-4.5% for `full`, -6.6% for `graph`). What remains is cuBLAS: its float32
  matrix products are 64 to 72% of a graph's GPU time and run at about 5 TFLOP/s of the card's 31 because they are skinny. They must stay
  cuBLAS's own kernels for the bits to stay (a concatenated weight changes the bits, a Triton product is 1.5 to 2.3 times slower).
* **CPU.** Roughly 60% of a forecast are MKL float32 matrix products (57% in the stage log's profile of a 256-step request; 12.4 GFLOP for the median
  NASA forecast); the rest are about 1,300 small operations (multiplications, copies, sums, the attention kernel), each of a few microseconds.

## What was tried (the details and numbers are in the stage log)

| Idea | Result |
|---|---|
| A matrix-product kernel of our own that reproduces MKL's bits (found by probing MKL's summation order: blocks of 192 along K, each a chain of fused multiply-adds, added in order) | Bit-identical to MKL for every shape of the model with 13 or more rows, and at MKL's speed for the median forecast (316 against 327 GFLOP/s at 184 rows; twice as fast below 25 rows): not shipped |
| More CPU threads (12 with SMT) for the products | 600 against 340 GFLOP/s in a microbenchmark with pinned threads, but 10 times slower in the model (switching a team's size, or a second team, costs milliseconds of thread wake-ups under WSL2) |
| Two thread teams for the large products (Basin-215M: -22%) | Slower for Basin-Tiny |
| `x.square()` as `x * x`, a cheaper rotary swap, fewer copies | CPU -1.6%, eager GPU -1% (same bits) |
| The head's history-only kernels on a second stream inside the graph | -4.5% (`full`), -6.6% (`graph`), measured with both variants in one process, alternating request by request. 20,000 stress replays, 480 forecasts with forced stream interleavings (GPU sleeps at four places of the generated code) and a failing-plan test: all identical in every bit. An independent read of the code found no race; the branch was checked on an RTX 4090 and an RTX 5090 as well (below) |
| Small chains inside the layers (attention gates, phases) on streams of their own | Slower (gates) or no change: two skinny products share the same multiprocessors |
| TF32 matrix products | 23% faster, but not the research code's bits (nMASE 0.459986 against 0.460048 on a subset): not used |

## Other GPUs (RunPod, 2027-01-02) and loading the model

An RTX 4090 and an RTX 5090 were rented for 10 to 20 minutes each (0.89 and 1.39 USD per hour, secure cloud, torch 2.12.0 with CUDA 13.0 and
Triton 3.7.0 installed by pip). On each, the same 250 random NASA cases were forecast by the research code and by all implementations of the
release folder; the medians are in milliseconds.

| GPU | Basin-Tiny: research / plain / `triton` / `graph` / `full` | Basin-215M: research / plain / `triton` / `full` |
|---|---|---|
| RTX 5070 (the desktop) | 25.6 / 15.0 / 10.0 / 4.1 / 3.8 | 29.4 / 19.7 / 15.7 / 12.6 |
| RTX 4090 (RunPod) | 32.2 / 22.3 / 13.7 / 2.6 / 2.1 | 41.3 / 26.0 / 15.4 / 5.7 |
| RTX 5090 (RunPod) | 20.6 / 14.0 / 8.2 / 2.6 / 2.2 | 23.3 / 15.8 / 9.4 / 5.9 |

On every card every implementation gave the research code's forecasts of that card in every raw bit (250 of 250, in both models, the second
stream in the graphs included). Different cards round differently, plain PyTorch included, so a forecast from one card differs a little from
the same forecast from another (largest difference 0.001 of the history's standard deviation for Basin-Tiny, 0.004 for Basin-215M, median
case about 1e-5 to 1e-6). The eager and research numbers of the pods are the speed of each rented host's CPU and differ a lot between the
pods; the graph versions do not.

`load_model()` itself was tested on all three cards and on the CPUs (`load_model_check.py`, in the stage folder): default load with its
start-up check, 32 requests of every kind (lengths 1 to 3,000, gaps, constant and extreme series, float64 and torch inputs, 0 to 5
covariates) against plain PyTorch in every raw bit, the same request again and shapes in alternation, wrong inputs, every explicit backend,
`warmup()` and repeated load / delete cycles. Every check passed for Basin-Tiny and Basin-215M from the release folder alone (13 of 13 and
11 of 11 on the GPUs, 7 of 7 and 8 or 9 of 9 on the CPUs). One behaviour to know: Basin-215M's explicit `pytorch-split` backend measures itself
when it is loaded and refuses to run when the two-thread-team split is less than 1.15 times faster, which varies from load to load (the default
`load_model(path)` then runs plain PyTorch; the bits are the same).

## Why not ten times faster than the fastest tiny peer

The aim set was ten times faster than Simons-25M on the CPU and in plain PyTorch on the GPU: 4.4 ms and 1.3 ms. The median forecast is 12.4 GFLOP of float32
products. 4.4 ms on the CPU needs 2.8 TFLOP/s, about 3.1 times the float32 peak of the six cores (about 900 GFLOP/s) and 7 times what MKL
reaches; 1.3 ms on the GPU needs more than 10 TFLOP/s for the products alone, twice what cuBLAS reaches on these shapes. The previous Basin-Tiny reached 1.4 ms
because its recipe ran the linear layers in bfloat16 on tensor cores; this model's recipe is float32 and the rule here is the same bits.

## Reproduce

```
bash src/20_latency_study/run_all.sh --only 'basin_tiny_v2|simons_25m' --force      # the table (about 25 minutes; the milliseconds follow the state of the machine, so read them beside Simons-25M)
python src/21_basin_tiny_v2_kernels/bench_latency.py --device cuda --ref-module src/21_basin_tiny_v2_kernels/research.py   # paired, bench set
python src/21_basin_tiny_v2_kernels/full_eval.py --device cuda --repeat 3 --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py   # all 13,306 cases bit for bit
python src/21_basin_tiny_v2_kernels/stress_branch.py 1500 basin_tiny_v2_full   # graph replays against plain PyTorch, raw bits
python src/21_basin_tiny_v2_kernels/interleave_check.py                        # forced interleavings of the two streams
python src/21_basin_tiny_v2_kernels/fail_path_check.py                         # a failing plan: the fallback keeps the bits
python src/21_basin_tiny_v2_kernels/load_model_check.py --entry basin_tiny_v2 --release results/basin_tiny_v2_release/basin-tiny   # load_model() as a user calls it
python src/21_basin_tiny_v2_kernels/cross_gpu_check.py check --release results/basin_tiny_v2_release/basin-tiny   # on another GPU
```
