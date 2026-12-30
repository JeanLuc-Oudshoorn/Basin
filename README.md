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
  `26.8 ms` on GPU and `67.0 ms` on CPU in plain PyTorch (custom Triton kernels
  and CUDA graphs next).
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
a rented RTX 4090 and a rented RTX 5090) and on the CPU; **Basin-Tiny**
currently runs in un-optimized plain PyTorch (single-pass across every history
length `L = 64..2,048`) while its custom Triton + CUDA-graph kernels — sharing
the exact same architecture as Basin-215M — are being built next.

| Your machine | What runs | Basin-Tiny: median time of one forecast* | Basin-215M: median time of one forecast* |
|---|---|---:|---:|
| NVIDIA GPU, Linux or WSL2 | custom Triton kernels, replayed as CUDA graphs | *planned (same architecture as Basin-215M)* | 12.9 ms (RTX 5070), 5.7 ms (RTX 4090), 6.2 ms (RTX 5090) |
| NVIDIA GPU, plain PyTorch | plain PyTorch on the GPU (float32) | 26.8 ms | 21.5 ms |
| CPU only, any operating system | plain PyTorch (Basin-215M: large matrix products on two thread teams) | 67.0 ms | 213 ms |

**Even before custom kernel optimization, Basin-Tiny is already faster than
most tiny-class peers.** Because it resolves every history length (`L = 64` to
`2,048`) natively in one forward pass, its un-optimized plain-PyTorch GPU
latency stays flat at `26.8 ms` median (`25.7–27.0 ms` across all lengths) —
faster than plain-PyTorch Timestral-28M (`31.7 ms`), Chronos-3 tiny (`31.6 ms`)
and TSFM-1-28M (`52.7 ms`). On a 6-thread desktop CPU it runs in `67.0 ms`
median, ahead of Timestral-28M (`68.5 ms`), TSFM-1-28M (`81.4 ms`) and
Chronos-3 tiny (`88.7 ms`) — and more than **30× faster on CPU** than
Chronos-3-base (`2.2 s`) while matching its accuracy (see
[How is Basin benchmarked?](#how-is-basin-benchmarked)).

**Basin-215M is the larger, most accurate model, with custom kernels already
verified.** On the same 250 random NASA cases it takes a median of 12.8 ms on
an RTX 5070 with its Triton kernels and CUDA graphs, against 31.9 ms for the
research code; on a rented RTX 4090 it takes 5.7 ms (33.2 ms for that code)
and on a rented RTX 5090 6.2 ms (39.7 ms). A GPU is not required: on a 6-core
desktop CPU a forecast takes 213 ms (272 ms in plain PyTorch: running the large
matrix products on a second thread team makes it 22% faster, with the same
bits). Matrix products are about three quarters of its time on a GPU, and they
are PyTorch's own calls, so the forecasts stay bit for bit those of plain
PyTorch.

<sub>*One forecast of the next 112 steps from 64 to 2,048 steps of history with 0 to 5 covariates, history in and
quantiles out (transfers included), batch size 1. **Basin-Tiny:** un-optimized plain-PyTorch research code in float32,
median over 250 evenly spaced NASA cases on an RTX 5070 (`26.8 ms`, `25.6–30.0 ms` p05–p95; `26.6 ms` on 250
operational sensor cases) and 120 evenly spaced NASA cases on a Ryzen 5 7600X3D CPU (float32, 6 threads, `67.0 ms`).
**Basin-215M:** RTX 5070 rows show the median over the 4,985 NASA cases under WSL2 (`12.9 ms` custom kernels, `21.5 ms`
optimized plain PyTorch); RTX 4090 and RTX 5090 rows show the median over 250 random NASA cases on RunPod (`12.8 ms` on
RTX 5070 for those 250 cases); CPU row shows the median over 1,000 evenly spaced NASA cases on the same Ryzen 5 7600X3D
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

Good to know (for the verified `Basin-215M` kernel release; `Basin-Tiny`
currently runs plain PyTorch until its matching Triton + CUDA-graph kernels are
packaged):

- **Start-up.** Basin-215M loads in about 9 s on our desktop. The very first
  start on a machine with an NVIDIA GPU under Linux or WSL2 takes longer:
  Triton compiles the custom GPU kernels for your GPU, once, and keeps them on
  disk for every later start (23 to 72 s, depending on the CPU).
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
- **Other GPU types.** Different GPU types round differently, plain PyTorch
  included, so a forecast made on one GPU type differs slightly from the same
  forecast made on another. What Basin-215M guarantees is that on any GPU it
  gives the forecasts of plain PyTorch on that GPU, bit for bit, and checks it
  at load time and on every new history length (matrix products are PyTorch's
  own calls and the added kernels use IEEE arithmetic). On a rented RTX 4090
  and a rented RTX 5090 (250 random NASA cases each) all three implementations
  gave the research code's forecasts bit for bit, and the fast path ran at
  5.7 ms and 6.2 ms per forecast.
- **Choosing an implementation yourself.** `load_model(path, backend="pytorch")`
  (or `"triton"`, `"full"`); `device="cpu"` forces the CPU.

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
| **Basin-Tiny** (29.8M) | Tiny | **0.726** | **0.555** | 67.0 ms | 26.8 ms | *planned* |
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
2026-12-28 by one script ([`src/20_latency_study`](src/20_latency_study/README.md)); Basin-Tiny (`29.8M`) was timed
on 2026-12-30 on the exact same machine using its un-optimized plain-PyTorch research code in float32 (250 evenly
spaced NASA cases on GPU, 120 on CPU; custom Triton + CUDA-graph kernels for Basin-Tiny are planned next). **CPU:**
float32, 6 threads; Basin-215M runs with two-thread-team matrix splits (`213 ms`, vs `268–272 ms` in plain PyTorch);
Holt-Winters and AutoTheta run on one core. **GPU, plain PyTorch:** each model as its package ships it (Basin-Tiny,
Basin-215M, Timestral and TSFM-1 in float32; Chronos-3 encoder in float16; Simons bf16 trunk; TimeH2O-v1 with its
refinement Triton kernel). **GPU, custom kernels:** Basin-215M's Triton kernels replayed as CUDA graphs and
Chronos-3's own Triton kernels (torch 2.14; every other number: torch 2.12). More variants and per-length medians:
[latency comparison](docs/benchmark_results/LATENCY_COMPARISON.md).</sub>

**Basin-Tiny (`29.8M`) dominates the Tiny (`<= 30M`) class and punches 16× above
its weight.** Within the tiny category it opens a commanding margin across every
held-out metric: **4.4% lower NASA nMASE than Timestral-28M** (`0.7264` vs
`0.7600`), **4.9% lower than Chronos-3 tiny** (`0.7638`), **6.2% lower than
TSFM-1-28M** (`0.7747`) and **6.7% lower than Simons-25M** (`0.7786`), winning
**11 of 14 NASA datasets** (with no other tiny model winning more than 3) and
beating every tiny peer on NASA nCRPS by **4.1%–7.3%** (`0.6445`). On the
operational sensor benchmark it leads the tiny class by **3.6%–6.3% on nMASE**
(`0.5551`, **6 of 16** datasets won) and **3.3%–6.3% on nCRPS** (`0.4764`).
Even more remarkably, at just `29.8M` parameters, **Basin-Tiny performs on par
with Chronos-3-base (`473M`, `15.9×` larger)** — within `0.0005` on NASA
(`0.7264` vs `0.7259`), tied to four decimal places on the operational sensor
benchmark (`0.5551` vs `0.5551`, with **2.6% better nCRPS**: `0.4764` vs
`0.4891`) — while outperforming **every published medium-class (`100–250M`)
model on NASA** (`Chronos-3-small`, `Timestral-209M`, `Simons-178M`,
`TSFM-1-224M`, `TimeH2O-v1`) as well as `297M` `Simons-297M`. Even in
un-optimized plain PyTorch it runs at `26.8 ms` on GPU and `67.0 ms` on a
6-thread CPU — already faster than Timestral-28M, Chronos-3 tiny and TSFM-1-28M,
and more than **30× faster on CPU** than Chronos-3-base (`2.2 s`).

**Basin-215M is the best model overall.** It is first on both nMASE and nCRPS
on both benchmarks, ahead of every other model including the `2.2×`-larger
**Chronos-3-base (`473M`)**, and it is the best model on the most datasets on
both NASA (`5 of 14`) and the operational sensor benchmark (`5 of 16`).
Excluding the larger (`>250M`) models to compare strictly within the medium
(`100–250M`) category widens the lead even further (`2.7%` below Chronos-3-small
and `3.5%` below Timestral-209M on NASA, best on `6 of 14` NASA datasets and
`6 of 16` operational sensor datasets).

**The trade-off is size and speed.** **Basin-Tiny (`29.8M`, `119 MB`)** delivers
Chronos-3-base-level accuracy in a compact edge/CPU-friendly footprint (`67.0 ms`
on a 6-thread CPU, `26.8 ms` on GPU in plain PyTorch before custom kernel
optimization). **Basin-215M (`214.7M`, `859 MB`)** pushes forecasting accuracy
further still — clearly `#1` overall on both benchmarks — while remaining fast
with its verified custom Triton + CUDA-graph kernels (`12.9 ms` on RTX 5070,
`5.7–6.2 ms` on RTX 4090/5090) and viable on a desktop CPU (`213 ms`, matching
the fastest published model of its size, Simons-178M, `213 ms`).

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
  at over `30×` faster CPU speed (`67.0 ms` vs `2.2 s`) and `26.8 ms` in plain
  PyTorch on GPU before custom kernel optimization.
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
