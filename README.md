<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/basin_wordmark_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/basin_wordmark_light.png">
    <img src="assets/basin_wordmark_light.png" alt="Basin logo" width="760">
  </picture>
</p>

# Basin

Basin is a **time-series foundation model (TSFM) for the operational domain**:
sensor readings, process measurements, equipment telemetry, energy and
utility loads, and similar data from running systems. Built on a **specialized
multivariate patch Transformer** architecture, Basin ships in two practical
sizes tuned for **fast, accurate short- to medium-term forecasts**:

- **Basin-Tiny (`29.8M` parameters):** by far the most accurate model in the
  tiny (`<= 30M`) category — **4.4% to 6.7% lower NASA nMASE than every tiny
  peer (`11 of 14` datasets won)**, performing **on par with the `15.9×`-larger
  Chronos-3-base (`473M`)** across both held-out benchmarks while running in
  `4.0 ms` on GPU (custom Triton kernels and CUDA graphs; `16.6 ms` in plain
  PyTorch) and `54.1 ms` on CPU.
- **Basin-215M (`214.7M` parameters, Medium):** higher forecasting accuracy
  while remaining CPU-viable (`12.9 ms` per forecast on GPU with its custom
  Triton kernels and CUDA graphs, `213 ms` on CPU) — **comfortably beating
  every other state-of-the-art model** on both the NASA PCoE benchmark and the
  operational sensor benchmark, including the `2.2×`-larger **Chronos-3-base
  (`473M`)**.

You give Basin the recent history of one or more series, optionally with
related covariates, and it returns probabilistic forecasts (nine quantiles,
`0.1` to `0.9`, the median among them) without any per-dataset training.

The technical documentation (architectures, benchmarks, latency audits and
training data provenance) lives in [`docs/`](docs/). Start with the
[Basin-Tiny architecture](docs/BASIN_TINY_ARCHITECTURE.md),
[Basin-215M architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md),
[Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md)
and [Basin-215M benchmark report](docs/benchmark_results/BASIN_215M_BENCHMARK.md).

## Quickstart

Basin ships as one model per size, **Basin-Tiny** (29.8M parameters) and
**Basin-215M** (214.7M parameters), built on the same unified `p = 16`
bidirectional patch-Transformer architecture. **Basin-215M** already ships with
custom Triton kernels, CUDA-graph replay and two-thread-team CPU matrix splits
verified bit for bit against plain PyTorch on every GPU we tried (an RTX 5070,
a rented RTX 4090 and a rented RTX 5090) and on the CPU; **Basin-Tiny** (single
pass across every history length `L = 64..2,048`) ships the same kernels, on the
RTX 5070, a rented RTX 4090 and a rented RTX 5090 verified bit for bit against plain PyTorch, a version that replays the
plain PyTorch operations from CUDA graphs (no Triton needed) and plain PyTorch
for the CPU.

| Your machine | What runs | Basin-Tiny: median time of one forecast* | Basin-215M: median time of one forecast* |
|---|---|---:|---:|
| NVIDIA GPU, Linux or WSL2 | custom Triton kernels, replayed as CUDA graphs | 4.0 ms (RTX 5070), 2.1 ms (RTX 4090), 2.2 ms (RTX 5090) | 12.9 ms (RTX 5070), 5.7 ms (RTX 4090), 5.9 ms (RTX 5090) |
| NVIDIA GPU with CUDA PyTorch (Triton not needed) | the operations of plain PyTorch, replayed as CUDA graphs | 4.4 ms | – |
| NVIDIA GPU, plain PyTorch | plain PyTorch on the GPU (float32) | 16.6 ms | 21.5 ms |
| CPU only, any operating system | plain PyTorch (Basin-215M: large matrix products on two thread teams) | 54.1 ms | 213 ms |

**Basin-Tiny is faster than most tiny-class peers, with the research code's exact
bits.** Because it resolves every history length (`L = 64` to `2,048`) natively
in one forward pass, its time grows only with the amount of history it is
given. With its Triton kernels replayed as CUDA graphs it takes `4.0 ms` median
on an RTX 5070: 3.4× faster than the fastest published tiny model on a GPU
(Simons-25M, `13.4 ms`) and 6.8× faster than Chronos-3 tiny with its own
kernels (`27.2 ms`). Replaying the plain PyTorch operations from CUDA graphs,
with no custom kernel at all, takes `4.4 ms`, and eager plain PyTorch `16.6 ms`
— faster than plain-PyTorch Timestral-28M (`31.7 ms`), Chronos-3 tiny
(`31.6 ms`) and TSFM-1-28M (`52.7 ms`). On a 6-thread desktop CPU it runs in
`54.1 ms` median, ahead of Timestral-28M (`68.5 ms`), TSFM-1-28M (`81.4 ms`)
and Chronos-3 tiny (`88.7 ms`) — and more than **40× faster on CPU** than
Chronos-3-base (`2.2 s`) while matching its accuracy (see
[How is Basin benchmarked?](#how-is-basin-benchmarked)). Simons-25M, whose NASA
nMASE is 7% higher, is faster in eager plain PyTorch (`13.4 ms`) and on the CPU
(`47.9 ms`). Basin-Tiny runs in float32 and
every forecast of every version is the research code's, bit for bit (all 4,985
NASA, 4,330 operational and 3,991 validation cases were compared).

**Basin-215M is the larger, most accurate model, with custom kernels already
verified.** On the same 250 random NASA cases it takes a median of 12.8 ms on
an RTX 5070 with its Triton kernels and CUDA graphs, against 31.9 ms for the
research code; on a rented RTX 4090 it takes 5.7 ms (41.3 ms for that code)
and on a rented RTX 5090 5.9 ms (23.3 ms). A GPU is not required: on a 6-core
desktop CPU a forecast takes 213 ms (272 ms in plain PyTorch: running the large
matrix products on a second thread team makes it 22% faster, with the same
bits). Matrix products are about three quarters of its time on a GPU, and they
are PyTorch's own calls, so the forecasts stay bit for bit those of plain
PyTorch.

<sub>*One forecast of the next 112 steps from 64 to 2,048 steps of history with 0 to 5 covariates, history in and
quantiles out (transfers included), batch size 1. **Basin-Tiny:** median over
the 4,985 NASA cases on the RTX 5070 (`4.0 ms` Triton kernels in CUDA graphs, `4.4 ms` plain PyTorch operations in CUDA
graphs, `16.6 ms` eager PyTorch; the research code takes `26.8 ms`) and on the Ryzen 5 7600X3D CPU (float32, 6 threads,
`54.1 ms` in plain PyTorch; the research code `67.0 ms`).
**Basin-215M:** RTX 5070 rows show the median over the 4,985 NASA cases under WSL2 (`12.9 ms` custom kernels, `21.5 ms`
optimized plain PyTorch); RTX 4090 and RTX 5090 rows (both models) show the median over the same 250 random NASA cases on RunPod, measured on 2027-01-02
(the first RunPod run of Basin-215M, on 2026-12-27, read `5.7 ms` and `6.2 ms`; the rented hosts differ in speed, so the research
code's times there differ a lot from pod to pod; the RTX 5070 reads `12.8 ms` for Basin-215M on those 250 cases); CPU row shows the median over 1,000 evenly spaced NASA cases on the same Ryzen 5 7600X3D
(`213 ms` with two-thread-team matrix splits, `268–272 ms` in plain PyTorch). Both models run in float32 everywhere.
How Basin-215M's kernels were built and verified:
[Basin-215M latency report](docs/benchmark_results/BASIN_215M_FULL_LATENCY.md).</sub>

### 1. Get the model

> **Coming soon:** the models will be published on Hugging Face as one folder
> each, `basin-tiny/` and `basin-215m/`: the weights (`model.safetensors`),
> `config.json`, the entry point (`basin_tiny.py` or `basin_215m.py`) and the
> implementation files it chooses from.

### 2. Install the dependencies

```bash
pip install torch numpy safetensors
```

On Linux the GPU builds of torch already bring Triton, which the fast path
needs. On Windows or without a GPU the same install runs plain PyTorch.

### 3. Forecast

Both models are used the same way; swap `basin_215m` for `basin_tiny` (and the folder) to use the other.

```python
import sys
import numpy as np

sys.path.insert(0, "path/to/basin-215m")
from basin_215m import load_model

model = load_model("path/to/basin-215m")  # the GPU if there is one, else the CPU
print(model.backend)  # "full" (Triton kernels + CUDA graphs), "triton" or "pytorch"

# the history of the target series; NaN marks missing values (the last 2,048 steps are used)
context = np.random.randn(512).cumsum().astype(np.float32)
# optional: other series on the same time axis (history only); the benchmarks use up to five
covariates = np.random.randn(3, 512).astype(np.float32)

quantiles = model.forecast(context, covariates)  # (9, 112): quantiles 0.1 to 0.9
median = quantiles[4]
```

Good to know (the numbers are Basin-215M's unless Basin-Tiny is named):

- **Start-up.** Basin-215M loads in about 9 s on our desktop. The very first
  start on a machine with an NVIDIA GPU under Linux or WSL2 takes longer:
  Triton compiles the custom GPU kernels for your GPU, once, and keeps them on
  disk for every later start (23 to 72 s, depending on the CPU). Basin-Tiny
  takes 27 s to start (65 s the first time) and under a second on a CPU.
- **First requests of a history length.** Basin-215M runs its first request of
  a history length in plain PyTorch (about 30 ms); its second takes about
  0.4 s, because it builds the kernel plan of that length and records the
  graph; from the third on the graph is replayed. Call
  `model.warmup([256, 512, 1024], covariates=[0, 3])` at start-up to prepare
  the lengths you expect ahead of time. Graphs live in GPU memory (2 to 4 MB
  each for Basin-215M) and cannot be saved to disk: they hold memory addresses
  of the process that recorded them.
- **On a CPU.** Basin-215M's `load_model` first tries a version in which every
  large matrix product runs on two thread teams: MKL with one thread per core
  leaves about half of a core idle, and the second team uses it, cutting
  latency by 22% (213 ms instead of 272 ms) with the exact bits of plain
  PyTorch at the same number of threads (`BASIN_CPU_SPLIT=0` turns it off).
  Basin-Tiny's products are smaller, the split does not pay there (it measured
  3% slower at the median), so on a CPU it runs plain PyTorch. A matrix-product kernel of our own that
  reproduces MKL's bits exactly (MKL's summation order was probed and recovered) runs at MKL's speed at these
  sizes, and more hardware threads were slower or unreliable under WSL2; the
  [stage log](src/21_basin_tiny_v2_kernels/FULL_LOG.md) has the numbers.
- **Other GPU types.** Different GPU types round differently, plain PyTorch
  included, so a forecast made on one GPU type differs slightly from the same
  forecast made on another. What Basin-215M guarantees is that on any GPU it
  gives the forecasts of plain PyTorch on that GPU, bit for bit, and checks it
  at load time and on every new history length (matrix products are PyTorch's
  own calls and the added kernels use IEEE arithmetic). On a rented RTX 4090
  and a rented RTX 5090 (250 random NASA cases each) all three implementations
  gave the research code's forecasts bit for bit, and the fast path ran at
  5.7 ms and 5.9 ms per forecast. Basin-Tiny was checked the same way on 2027-01-02: all four
  implementations (`full`, `graph`, `triton`, `pytorch`) gave the research code's forecasts bit for bit on both cards, and the
  fast path ran at 2.1 ms (RTX 4090) and 2.2 ms (RTX 5090).
- **Choosing an implementation yourself.** `load_model(path, backend="pytorch")`
  (or `"triton"`, `"full"`, and for Basin-Tiny `"graph"`); `device="cpu"` forces the CPU.

## Why a TSFM only for the operational domain?

Most TSFMs try to do it all: one model for finance, weather, retail,
traffic, healthcare and industrial data at once. Basin deliberately does
not.

**Generalist knowledge often goes unused.** Picture a generalist TSFM hosted
on a cloud platform, making real-time predictions on sensor data from a
plant. It only ever sees operational data. Everything its pre-training
taught it about financial, economic, biological or retail time series is
never used, and that is how most practitioners work: within one domain,
never running their forecasting model across unrelated kinds of data.

**Capacity spent elsewhere is accuracy lost.** A model of fixed size
(especially a compact model like Basin-Tiny at 29.8M parameters) can only
learn so much. When it has to learn every domain, patterns from different
domains [compete for the same parameter space](https://arxiv.org/pdf/2605.29548),
and the rare, complex behaviour of any single domain gets crowded out.
Capacity spent on domains you never forecast is a direct opportunity cost in
accuracy on the one you do. Focusing on one domain leaves room for exactly
those rare and difficult cases: process upsets, equipment cycling,
control-loop behaviour and sensor faults.

**Other domains can even make the model worse.** Recent research from
Microsoft, [*Does Cross-Domain Pre-Training Truly Help Time Series
Foundation Models?*](https://www.microsoft.com/en-us/research/publication/does-cross-domain-pre-training-truly-help-time-series-foundation-models/),
finds that cross-domain pre-training can cause **negative transfer**. So the
cost is not just wasted capacity: data from other domains can actively hurt
performance on the domain you care about.

**Operational sensor data is scarce in public corpora.** Most open time
series data comes from finance, economics, weather, energy, traffic and
retail. Sensor data from cyber-physical systems mostly stays inside the
companies that run the plants. The authors of
[FactoryNet](https://arxiv.org/abs/2605.09081) note that open manufacturing
data lags far behind other modalities, and that no large pre-training corpus
exists for industrial time series.
[IND-Eval](https://neurips.cc/virtual/2026/poster/175071) likewise finds that
real industrial data is often too scarce to close domain-specific gaps. As a
result, a generalist trained on public data sees very little of the domain
Basin is built for.

In short, Basin is a specialist, not a generalist. Mainstream models such as Chronos-3 
and Timestral behave like general-purpose large language models, while Basin uses all 
its capacity for a single domain.

## What do you consider operational data?

Sensor data and other measurements from cyber-physical systems. The term
sounds more abstract than it is: a cyber-physical system is a physical
machine or process that software monitors and controls through sensors and
actuators. A CNC milling machine, for instance, measures its own
temperatures, pressures, spindle speed and vibration, and its controller
adjusts the machine based on those readings. Examples:

- shopfloor machines such as CNC milling machines, injection-moulding
  presses and packaging lines;
- the air compressor and doors of a metro train;
- the pumps and valves in a water distribution network;
- wind turbines, or the load on a power grid;
- the heating, ventilation and cooling of an office building or data centre;
- a reactor or distillation column in a chemical plant;
- turbofan engines, whose temperature, pressure and speed sensors drift as
  the engine degrades;
- bearings and gearboxes, monitored through vibration until they fail;
- cutting tools that slowly wear down during milling;
- Li-ion batteries, whose capacity and impedance change over hundreds of
  charge and discharge cycles;
- power electronics such as IGBTs, MOSFETs and capacitors that age under
  thermal and electrical stress;
- composite and aluminium structures in which fatigue cracks grow.

## How is Basin benchmarked?

Our primary benchmark is the
[data set repository of NASA's Prognostics Center of Excellence (PCoE)](https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/).
We use every dataset we could obtain there that is long enough to forecast
except Algae Raceway, which is a biological rather than an operational
dataset: **fourteen datasets** in total, covering batteries, bearings, a
milling machine, turbofan engines, power transistors, capacitors, composite
materials, riveted joints and a satellite power system — **4,985 forecasting
cases** in all. None of it was used for training.

We chose these datasets for three reasons:

1. **Quality and real-world relevance.** NASA is a world leader in engineering
   cyber-physical systems, so its curated datasets are high quality, unlike
   data from an unknown source. And because they belong to a prognostics
   centre, they were collected specifically to predict future outcomes —
   exactly what a forecast does.
2. **Variety, without cherry-picking.** Fourteen diverse datasets across
   machines, energy storage, electronics and structures measure performance
   across the operational domain, and because we did not assemble the
   collection ourselves it cannot be cherry-picked.
3. **Reproducibility.** The data is publicly available, so anyone can
   reproduce the results.

### Results: Basin-Tiny (`29.8M`) and Basin-215M (`214.7M`)

The primary score is **nMASE**: the error of the median forecast divided by the
error of the naive forecast (the last value carried forward), averaged as a
geometric mean so that every dataset counts the same. **Lower is better; below
1 beats the naive forecast.** The table gives nMASE only; the benchmark reports
add **nCRPS** (probabilistic error across all nine quantiles, `0.1–0.9`),
per-dataset tables and validation results.

To support the 14-dataset NASA primary benchmark on more data, we also ran a
second strictly held-out **operational sensor benchmark** (16 independent
public datasets of machining, motors, pumps, turbines, drives, batteries and a
building — 4,330 cases, gathered in one search before evaluation and run once).
Because we assembled it ourselves from independent recordings rather than an
externally curated collection, it serves as a secondary double-check supporting
NASA rather than replacing it.

Models are sorted by NASA nMASE, best first. The **Group** column gives the size
class: **Tiny** (`<= 30M` parameters), **Medium** (`100–250M`) and **Large**
(`> 250M`); the two classical methods form a group of their own. **Bold** marks
the best score in a group.

| Model | Group | NASA nMASE (14 datasets) | Operational sensor nMASE (16 datasets) | CPU | GPU, plain PyTorch | GPU, custom kernels |
|---|---|---:|---:|---:|---:|---:|
| **Basin-215M** (214.7M) | Medium | **0.713** | **0.542** | **213 ms** | 21.5 ms | **12.9 ms** |
| Chronos-3-base (473M) | Large | **0.726** | **0.555** | 2.2 s | 117 ms | 96.3 ms |
| **Basin-Tiny** (29.8M) | Tiny | **0.726** | **0.555** | 54.1 ms | 16.6 ms | **4.0 ms** |
| Chronos-3-small (156M) | Medium | 0.732 | 0.563 | 582 ms | 67.5 ms | 56.1 ms |
| Timestral-209M (209M) | Medium | 0.738 | 0.549 | 334 ms | 50.4 ms | – |
| Timestral-28M (28M) | Tiny | 0.760 | 0.576 | 68.5 ms | 31.7 ms | – |
| Chronos-3 tiny (25M) | Tiny | 0.764 | 0.586 | 88.7 ms | 31.6 ms | 27.2 ms |
| Simons-178M (178M) | Medium | 0.767 | 0.574 | **213 ms** | **13.8 ms** | – |
| TSFM-1-224M (224M) | Medium | 0.770 | 0.570 | 392 ms | 81.2 ms | – |
| Simons-297M (297M) | Large | 0.771 | 0.580 | **321 ms** | **14.7 ms** | – |
| TimeH2O-v1 (108.8M) | Medium | 0.773 | 0.561 | 445 ms | 167 ms | – |
| TSFM-1-28M (26.9M) | Tiny | 0.775 | 0.577 | 81.4 ms | 52.7 ms | – |
| Simons-25M (25.1M) | Tiny | 0.779 | 0.592 | **47.9 ms** | **13.4 ms** | – |
| Holt-Winters | Classical | **1.029** | 0.919 | 18.8 ms | – | – |
| AutoTheta | Classical | 1.052 | **0.882** | **15.3 ms** | – | – |

<sub>Median time of one forecast (64 to 2,048 steps of history, 0 to 5 covariates, one case per call, batch size 1,
history in and quantiles out, covariates given to the models that use them) on the desktop Basin was developed on
(AMD Ryzen 5 7600X3D, RTX 5070, WSL2, nothing else running). All comparison models and Basin-215M were measured on
2026-12-28, and Basin-Tiny (`29.8M`) on 2027-01-01 (23:28 to 23:48) on the exact same machine, by one script
([`src/20_latency_study`](src/20_latency_study/README.md)), Basin-Tiny over all 4,985 NASA cases (its plain-PyTorch
operations replayed from CUDA graphs, with no custom kernel, take `4.4 ms`). Simons-25M, timed beside Basin-Tiny in that session,
read `12.8 ms` (GPU, plain PyTorch) and `44.2 ms` (CPU), 4% and 8% below its numbers of 2026-12-28 in the table: the machine
was quieter than on that morning, so Basin-Tiny's milliseconds are a little favourable next to the table's, and the ratios of one
session are in [Basin-Tiny latency](docs/benchmark_results/BASIN_TINY_LATENCY.md). **CPU:**
float32, 6 threads; Basin-215M runs with two-thread-team matrix splits (`213 ms`, vs `268–272 ms` in plain PyTorch);
Holt-Winters and AutoTheta run on one core. **GPU, plain PyTorch:** each model as its package ships it (Basin-Tiny,
Basin-215M, Timestral and TSFM-1 in float32; Chronos-3 encoder in float16; Simons bf16 trunk; TimeH2O-v1 with its
refinement Triton kernel). **GPU, custom kernels:** Basin-Tiny's and Basin-215M's Triton kernels replayed as CUDA graphs and
Chronos-3's own Triton kernels (torch 2.14; every other number: torch 2.12). More variants and per-length medians:
[latency comparison](docs/benchmark_results/LATENCY_COMPARISON.md); how Basin-Tiny's implementations were made fast with the research
code's exact bits: [Basin-Tiny latency](docs/benchmark_results/BASIN_TINY_LATENCY.md).</sub>

Basin-Tiny (29.8M) is the best model of the tiny class (`<= 30M`) on every held-out
metric. On NASA its nMASE is 4–7% lower than that of the other tiny models, it wins 11
of the 14 datasets (no other tiny model wins more than 3), and its nCRPS is 4–7% lower.
On the operational sensor benchmark the margin is 4–6% on nMASE and 3–6% on nCRPS. It
matches Chronos-3-base (473M, 16 times larger) on both benchmarks, and it beats every
published medium-class (100–250M) model on NASA, as well as Simons-297M. It is also fast:
on the GPU it forecasts in a few milliseconds with its custom kernels, and on a 6-thread
CPU it is faster than Timestral-28M, Chronos-3 tiny and TSFM-1-28M and over 40 times
faster than Chronos-3-base.

Basin-215M is the best model overall: first on nMASE and nCRPS on both benchmarks, ahead
of every other model including the 2.2 times larger Chronos-3-base, and the best on the
most datasets on both NASA (5 of 14) and the operational benchmark (5 of 16). Within the
medium category (100–250M) the lead widens (2.7% below Chronos-3-small and 3.5% below
Timestral-209M on NASA).

The trade-off is size and speed. Basin-Tiny (119 MB) gives Chronos-3-base-level accuracy in
a footprint that suits edge devices and CPUs. Basin-215M (859 MB) is more accurate still,
and stays fast with its custom Triton and CUDA-graph kernels, and on a desktop CPU it
matches the fastest published model of its size (Simons-178M). The exact times are in the
table above.

The NASA datasets are on average hard to forecast: both classical models,
Holt-Winters and AutoTheta, score worse than the naive forecast on NASA and
fall far behind every time-series foundation model on both benchmarks.

Full per-dataset tables, quantile scores (`nCRPS`), validation results
(`val_add_v5`), and latency details are in the
[Basin-215M benchmark report](docs/benchmark_results/BASIN_215M_BENCHMARK.md),
the [Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md),
and the [operational sensor benchmark report](docs/benchmark_results/OPERATIONAL_BENCHMARK.md).

**Why not fev-bench or GIFT-Eval?** The two best-known TSFM benchmarks,
[fev-bench](https://github.com/autogluon/fev) and
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval), have no
domain for operational data, meaning measurements of cyber-physical systems.
Some of their domains overlap a little, such as Energy or CloudOps, but
because real-world operational data is so scarce, it is not properly
represented in these benchmarks.

## Why a focus on short- to medium-term forecasting?

Many mainstream TSFMs forecast very long horizons, often more than 1,000
timesteps. That choice is not free.

Early in training, short-term and long-term accuracy improve together. Later
on they start to compete, and gains at long horizons can come at the cost of
the short term. With an equally weighted loss over a 1,000+ step horizon,
about **90% of the loss comes from steps 100 to 1,000**, so training is
dominated by the far future.

Basin instead forecasts **112 timesteps per pass** and spends its capacity on
making those steps accurate. If the short- to medium-term forecast is
accurate enough, you can always roll it over: Basin treats its own forecast
as observed data and forecasts the next block from there, as far ahead as you
like.

Many uses don't need long horizons at all. In anomaly detection, for
example, the actual values are already known: you re-forecast the series
and look for places where the actuals deviate strongly from the forecast. A
horizon of 1,000+ steps adds nothing there.

## Architecture

Both **Basin-Tiny** (`29.8M`) and **Basin-215M** (`214.7M`) share the **exact
same unified bidirectional multivariate patch-Transformer architecture**
(`src/18_basin_220m/model_220m.py`), differing only in width and depth:


- **Full-context bidirectional global float64 `asinh` normalization.** Operational
  sensors span more than 15 orders of magnitude and include sharp spikes and
  steep wear ramps. Both models standardize the full observed history (up to
  2,048 steps) in float64 and map it through odd-symmetric `asinh` (linear near
  zero, logarithmic in the tails), eliminating causal scale drift on shifting
  regimes.
- **Fine `p = 16` patching, multi-scale causal Conv stem & `LastPatchSkip`.**
  Packs up to 2,048 timesteps into at most 128 patches (`p = 16`) plus 7 exact
  future decoder queries (`7 × 16 = 112` steps), with a multi-scale causal
  convolutional stem (`k = 3, 7, 15, 31`) and a direct `LastPatchSkip` pathway
  into the decoder queries so short histories (`L = 64–128`) are resolved in one
  single model call with zero upsampling.
- **Multivariate Transformer with depth-adaptive covariate gating.** Basin-Tiny
  has 12 layers (`d_model = 384`, 6 heads, SwiGLU `d_ff = 992`, `29.68M`
  backbone params); Basin-215M has 16 layers (`d_model = 896`, 14 heads,
  `d_ff = 2,560`, `214.54M` backbone params). Both use QK-RMSNorm, Value-Residual
  skips, sigmoid output gating, **50% Partial RoPE**, and interleaved
  full-context **SeriesPhase Cross-Variate Attention** (6 layers in Basin-Tiny,
  8 in Basin-215M) with encoder `logV` self-bias and learnable per-head decoder
  self-bias (`dec_self_bias`) so early layers block distractor noise while deep
  layers admit physical driving covariates.
- **Anchor-gated 41-quantile head + strict-FP32 `LocalBoundaryHead`.** Predicts
  41 strictly monotone Gaussian-spaced quantiles in `asinh` space while a
  strict-FP32 `LocalBoundaryHead` refines the first 16 forecast steps directly
  in local step-scale units anchored to the last observed value.
- **`SurgicalCopyTrend` + `SafeQ` head** (`0.15M` parameters in Basin-Tiny,
  `0.18M` in Basin-215M). A compact self-checked module that blends the
  Transformer forecast with calmness- and holdout-gated repeating-pattern lookup
  and un-choked local linear, damped, and strictly curvature-gated quadratic
  trends (`SafeQ`).

For the full mathematical specifications, diagrams, and implementation
details, see the
[Basin-Tiny technical architecture](docs/BASIN_TINY_ARCHITECTURE.md) and the
[Basin-215M (Medium) technical architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md).

## Why this size?

Basin targets two practical model sizes rather than multi-billion-parameter
architectures:

- **Basin-Tiny (29.8M parameters, `119 MB`), for the edge and fast CPUs:** built
  for applications where **low latency, small memory footprint or CPU/edge
  deployment** matters most. It beats every other tiny-class TSFM by a wide
  margin on both NASA (`11 of 14` datasets won) and the operational sensor
  benchmark (`6 of 16`) — while matching `15.9×`-larger Chronos-3-base (`473M`)
  at over `40×` faster CPU speed (`54.1 ms` vs `2.2 s`), `16.6 ms` in plain
  PyTorch on GPU and `4.0 ms` with its custom kernels.
- **Basin-215M (214.7M parameters, `859 MB`), the mainstream model:** provides
  **the highest forecasting accuracy overall** — clearly beating every other
  medium- and large-class model including the `2.2×`-larger Chronos-3-base
  (`473M`) — while remaining **small enough to run on a modern CPU or a PC
  without a dedicated GPU** (`213 ms` on 6 CPU threads;
  `12.9 ms` on a GPU with its custom kernels).

Significantly larger models (500M–1B+ parameters) are usually **GPU-only** in
practice, and going much bigger buys less than people expect. Forecast error
falls only as a power law of model size: research on time-series models finds
the same [power-law scaling with parameter count](https://arxiv.org/abs/2405.13867)
as is known from [language models](https://arxiv.org/abs/2001.08361). Each
further step in accuracy therefore needs a many times larger model, while
latency, memory use and deployment cost grow with every step. Focusing on
**29.8M** for edge/CPU efficiency and **214.7M** for peak CPU-viable
accuracy hits the practical sweet spot for operational systems.


## How is Basin trained?

Both models are trained on the same unified **operational corpus** — combining
**106,760 real operational tables from 167 licence-verified public sources**
(bearings, machining, batteries, turbines, compressors, drones, welding, power
electronics, process plants and spacecraft), **350,000 Basin structural causal
model (SCM) tables**, a curated pool of **13,196 multivariate operational
tables**, and on-the-fly physics and stochastic generators (`synth_machinery_v9`,
rough operational telemetry, KernelSynth, coupled and switching systems) — using
a three-stage recipe:

1. **Full-context pre-training + truth-gated 7-teacher distillation.**
   Across all history lengths `L = 64..2,048`, training combines fresh
   ground-truth real and synthetic operational windows with a strictly clean
   `180,174`-window, anti-damped 7-teacher knowledge-distillation corpus
   (with sharp margin-masked fusion so large, fast excursions are never
   flattened) and online conditional covariate-regret hedging (`dual_cov`):
   - **Basin-215M** (`>37M` cumulative pre-training origins + `12,000`-step
     grand run): distilled from seven teachers combining internal Basin models
     and five published foundation models (Chronos-3-base, Chronos-3-small,
     Timestral-209M, TimeH2O-v1 and TSFM-1-224M).
   - **Basin-Tiny** (`14.4M` cumulative origins across a `60,000`-step
     from-scratch stage and a `22,000`-step polish stage on a single RTX 5070):
     distilled from the same `180,174` clean windows with **Basin-215M** as its
     lead teacher (`30.9%` wins) alongside the six complementary teachers.
2. **Weight-space interpolation (WiSE-FT soup).**
   End-of-run checkpoints are interpolated in weight space (`WiSE_BV_BB_40_60`),
   selected strictly on the 15-source held-out validation set (`val_add_v5`), to
   combine peak smooth-regime and peak rough/switching-regime generalization in
   one single model with zero test-time ensembling.
3. **Frozen-backbone `SafeQ` head calibration.**
   100% of the Transformer backbone (`29.68M` parameters in Basin-Tiny,
   `214.54M` in Basin-215M) is frozen and only the `SurgicalCopyTrend` + `SafeQ`
   head (`0.15M` and `0.18M` parameters) is calibrated for `2,400` steps so
   exact pattern copying and curvature-gated trends complement the backbone
   cleanly.

**Why not use only real data?** Plenty of economic and financial time series
are available online, but real operational data is scarce, and even much of
what you find is itself simulated. Every real dataset also needs a licence
check before it can be used. And even a large real dataset measures only a
single process, while a foundation model needs data on many different
processes. Synthetic generators can build a new coupled system for every
training example.

**Transparency.** Basin is built to be as transparent as possible. The
[training data inventory](docs/data_licenses/TRAINING_DATA.md) and
[attribution page](docs/data_licenses/ATTRIBUTIONS.md) list the exact
datasets Basin is trained on — along with every held-out benchmark and
validation source kept strictly out of training — and the full data,
training and kernel code is available in this repository.

Read more in the [Basin-Tiny technical architecture](docs/BASIN_TINY_ARCHITECTURE.md),
[Basin-215M technical architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md)
and [training data inventory](docs/data_licenses/TRAINING_DATA.md).

## Why is the project named Basin?

It is a loose analogy to a *data lake*. A TSFM's real competitive advantage
is its training data: the key is to train on a wide variety of the typical
cases *and* the rare, unusual ones that the model may come across in real
life within its domain. A basin is narrow compared with a lake but deep, and
that depth stands for the depth of the training data within one domain.

---

## Learn more

- [Basin-215M (Medium) technical architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md):
  16-layer bidirectional patch Transformer (`214.7M`), `LocalBoundaryHead`,
  per-head `dec_self_bias`, `SurgicalCopyTrend + SafeQ`, and training recipe
- [Basin-215M benchmark results](docs/benchmark_results/BASIN_215M_BENCHMARK.md):
  per-dataset NASA PCoE (14 datasets), operational sensor benchmark
  (16 datasets), validation results (`val_add_v5`), and latency comparisons
- [Basin-Tiny technical architecture](docs/BASIN_TINY_ARCHITECTURE.md):
  12-layer bidirectional patch Transformer (`29.8M`), `LocalBoundaryHead`,
  per-head `dec_self_bias`, `SurgicalCopyTrend + SafeQ`, and training recipe
- [Basin-Tiny benchmark results](docs/benchmark_results/BASIN_TINY_BENCHMARK.md):
  per-dataset NASA PCoE (14 datasets), operational sensor benchmark summary,
  validation results and latency comparisons
- [Operational sensor benchmark](docs/benchmark_results/OPERATIONAL_BENCHMARK.md):
  full 16-dataset independent operational sensor benchmark report
- [Basin-215M latency report](docs/benchmark_results/BASIN_215M_FULL_LATENCY.md):
  the Triton kernels and CUDA graph replay, the one-model release, start-up cost
  and the check on RTX 5070, RTX 4090 and RTX 5090 (forecasts bit for bit those of
  the research code on each); and the
  [plain-PyTorch stage](docs/benchmark_results/BASIN_215M_PYTORCH_LATENCY.md)
- [Basin-Tiny latency report](docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md):
  how the custom Triton kernels and CUDA graph replay were built and verified
  across RTX 5070, RTX 4090 and RTX 5090
- [Latency comparison](docs/benchmark_results/LATENCY_COMPARISON.md): the time of
  one forecast of every model of the benchmark table on a CPU and on an RTX 5070,
  plain PyTorch against custom kernels, with every variant the packages offer
- [Training data & licences](docs/data_licenses/TRAINING_DATA.md) and
  [attributions](docs/data_licenses/ATTRIBUTIONS.md): every real and
  synthetic source trained on, plus strictly held-out benchmarks
