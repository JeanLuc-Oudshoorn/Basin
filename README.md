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

- **Basin-Tiny (`29.6M` parameters):** the most accurate model in the tiny
  (`<= 30M`) category and **extremely fast** — `1.0–1.4 ms` per forecast on
  GPU with its custom Triton kernels and CUDA graphs (`70.9 ms` on CPU).
- **Basin-215M (`214.7M` parameters, Medium):** higher forecasting accuracy
  while remaining CPU-viable (`30.0 ms` in plain PyTorch on GPU, `339.5 ms`
  on CPU) — **comfortably beating every other state-of-the-art model** on both
  the NASA PCoE benchmark and the operational sensor benchmark, including the
  `2.2×`-larger **Chronos-3-base (`473M`)**.

You give Basin the recent history of one or more series, optionally with
related covariates, and it returns probabilistic forecasts (a median plus
nine quantiles) without any per-dataset training.

The technical documentation (architectures, benchmarks, latency audits and
training data provenance) lives in [`docs/`](docs/). Start with the
[Basin-Tiny architecture](docs/BASIN_TINY_ARCHITECTURE.md),
[Basin-215M architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md),
[Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md)
and [Basin-215M benchmark report](docs/benchmark_results/BASIN_215M_BENCHMARK.md).

## Quickstart

Basin-Tiny (29.6M parameters) ships as one model. When you load it, it runs
the fastest implementation your machine supports, and a check at load time
makes sure that implementation gives the same forecasts as plain PyTorch on
the same device: bit for bit on the GPU the kernels were written on (an
RTX 5070), to 3 significant digits on other GPU types (see "Other GPU types"
below). There is nothing to choose and nothing extra to install:

| Your machine | What runs | Median time of one forecast* |
|---|---|---:|
| NVIDIA GPU, Linux or WSL2 | custom Triton kernels, replayed as CUDA graphs | 1.3 ms (RTX 5070), 1.2 ms (RTX 4090), 1.0 ms (RTX 5090) |
| NVIDIA GPU, Windows | plain PyTorch on the GPU | 22.5 ms |
| CPU only, any operating system | plain PyTorch | 70.9 ms |

**With its custom Triton kernels and CUDA graph replay, Basin-Tiny is
extremely fast.** A forecast takes a median of 1.3 ms: about 15 times faster
than Holt-Winters (triple exponential smoothing, 20.1 ms) and about 12 times
faster than AutoTheta (16.4 ms), two classical forecasting methods that fit
a small statistical model to every series, and about 18 times faster than
Chronos-3 tiny with its own custom kernel (25.2 ms). It is also more accurate
than all three on the NASA benchmark (see [How is Basin benchmarked?](#how-is-basin-benchmarked)). The
classical methods were timed on the CPU, where they run.

<sub>*One forecast of the next 112 steps from 64 to 2,048 steps of history with 0 to 5 covariates, history in and
quantiles out (transfers included), batch size 1. GPU rows: median over the 4,985 cases of the NASA benchmark on an
RTX 5070 (bf16, measured under WSL2; the plain-PyTorch row was not timed on native Windows); CPU row: median of 120 real requests on a Ryzen 5 7600X3D (float32, 6 threads). The GPU runs in bf16
(the precision the model was trained and evaluated in) and the CPU in float32, so a forecast made on the CPU differs
slightly from the same forecast made on the GPU. How the kernels were built and verified:
[Basin-Tiny latency report](docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md).</sub>

### 1. Get the model

> **Coming soon:** the model will be published on Hugging Face as one folder,
> `basin-tiny/`: the weights (`model.safetensors`), `config.json`, the entry
> point `basin_tiny.py` and the three implementation files it chooses from.

### 2. Install the dependencies

```bash
pip install torch numpy safetensors
```

On Linux the GPU builds of torch already bring Triton, which the fast path
needs. On Windows or without a GPU the same install runs plain PyTorch.

### 3. Forecast

```python
import sys
import numpy as np

sys.path.insert(0, "path/to/basin-tiny")
from basin_tiny import load_model

model = load_model("path/to/basin-tiny")  # the GPU if there is one, else the CPU
print(model.backend)  # "full" (Triton kernels + CUDA graphs), "triton" or "pytorch"

# the history of the target series; NaN marks missing values (the last 2,048 steps are used)
context = np.random.randn(512).cumsum().astype(np.float32)
# optional: other series on the same time axis (history only); the benchmarks use up to five
covariates = np.random.randn(3, 512).astype(np.float32)

quantiles = model.forecast(context, covariates)  # (9, 112): quantiles 0.1 to 0.9
median = quantiles[4]
```

Good to know:

- **Start-up.** Loading takes about 5 s. The very first start on a machine
  with an NVIDIA GPU under Linux or WSL2 takes 30 to 50 s instead: Triton
  compiles the custom GPU kernels for your GPU, once, and keeps them on disk
  for every later start.
- **First request of a history length.** The fast path records a CUDA graph
  for each new history length (about 70 ms, at most about 0.2 s, once). Call
  `model.warmup([256, 512, 1024], covariates=[0, 3])` at start-up to record
  the lengths you expect ahead of time. Graphs live in GPU memory (about 16 MB
  each) and cannot be saved to disk: they hold memory addresses of the
  process that recorded them.
- **Other GPU types.** Different GPU types round differently, plain PyTorch
  included, so forecasts are bit for bit the same only on the GPU type the
  kernels were written on (the RTX 5070). On another GPU type the model
  checks every new history length against plain PyTorch on that GPU and uses
  the fast kernels when the typical forecast value agrees to 3 significant
  digits; that is how much plain PyTorch itself moves between GPU types.
  `model.exact` tells you which case you are in, and
  `load_model(path, tolerance=None)` asks for the same bits only. On a
  rented RTX 4090 and a rented RTX 5090 (250 random NASA cases each) the
  model ran the fast path at 1.2 ms and 1.0 ms per forecast, and the
  forecasts are effectively unchanged: nMASE 0.6065 on all three GPUs, and
  the error of a typical case moves by 0.02%.
- **Choosing an implementation yourself.** `load_model(path, backend="pytorch")`
  (or `"triton"`, `"full"`); `device="cpu"` forces the CPU.

---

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
(especially a compact model like Basin-Tiny at 29.6M parameters) can only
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

**A specialist, not a generalist.** Mainstream models such as Chronos-3 and
Timestral behave like general-purpose large language models, while Basin is
closer to a *small* language model specialised for one field.

## What do you consider operational data?

Sensor data and other measurements from **cyber-physical systems**. The term
sounds more abstract than it is: a cyber-physical system is a physical
machine or process that software monitors and controls through sensors and
actuators.

Shopfloor machines are a good example. A CNC milling machine, an
injection-moulding press or a packaging line measures its own temperatures,
pressures, spindle speeds and vibration, and its controller adjusts the
machine based on those readings. Other examples:

- the air compressor and doors of a metro train;
- the pumps and valves in a water distribution network;
- wind turbines, or the load on a power grid;
- the heating, ventilation and cooling of an office building or data centre;
- a reactor or distillation column in a chemical plant;
- jet engines and batteries that are monitored for wear.

Operational data is what these systems record while they run.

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

### Results: Basin-Tiny (`29.6M`) and Basin-215M (`214.7M`)

The primary score is **nMASE**: the error of the median forecast divided by the
error of the naive forecast (the last value carried forward), averaged as a
geometric mean so that every dataset counts the same. **Lower is better; below
1 beats the naive forecast.** We also report **nCRPS** (probabilistic error
across all nine quantiles, `0.1–0.9`).

To support the 14-dataset NASA primary benchmark on more data, we also ran a
second strictly held-out **operational sensor benchmark** (16 independent
public datasets of machining, motors, pumps, turbines, drives, batteries and a
building — 4,330 cases, gathered in one search before evaluation and run once).
Because we assembled it ourselves from independent recordings rather than an
externally curated collection, it serves as a secondary double-check supporting
NASA rather than replacing it.

#### Medium & Large comparison (`Basin-215M`, `214.7M` parameters)

**Basin-215M comfortably beats every other state-of-the-art model** across both
strictly held-out benchmarks — including **Chronos-3-base (`473M`), which is
`2.2×` larger**. It is first on both nMASE and nCRPS and is the best model on
the most datasets on both NASA (`5 of 14`) and the operational sensor
benchmark (`5 of 16`). Excluding the larger (`>250M`) models to compare
strictly within the medium (`100–250M`) category widens the lead even further
(`2.7%` below Chronos-3-small and `3.5%` below Timestral-209M on NASA, best on
`6 of 14` NASA datasets and `6 of 16` operational sensor datasets):

| Model | Parameters | Class | NASA nMASE (14 datasets) | NASA nCRPS | Operational sensor nMASE (16 datasets) | Operational sensor nCRPS |
|---|---:|---|---:|---:|---:|---:|
| **Basin-215M** | 214.7M | Medium | **0.713** | **0.633** | **0.543** | **0.463** |
| Chronos-3-base | 473M | Large | 0.726 | 0.639 | 0.555 | 0.489 |
| Chronos-3-small | 156M | Medium | 0.732 | 0.650 | 0.563 | 0.510 |
| Timestral-209M | 209M | Medium | 0.738 | 0.656 | 0.549 | 0.467 |
| Simons-178M | 178M | Medium | 0.767 | 0.676 | 0.574 | 0.496 |
| TSFM-1-224M | 224M | Medium | 0.770 | 0.688 | 0.570 | 0.489 |
| Simons-297M | 297M | Large | 0.771 | 0.682 | 0.580 | 0.496 |
| TimeH2O-v1 | 108.8M | Medium | 0.773 | 0.681 | 0.561 | 0.475 |
| Holt-Winters | – | Classical | 1.029 | 1.049 | 0.919 | 0.846 |
| AutoTheta | – | Classical | 1.052 | 1.015 | 0.882 | 0.895 |

Running natively in plain PyTorch with no custom kernels or CUDA graphs,
Basin-215M takes a median of **30.0 ms** per forecast on an RTX 5070 (float32;
32.5 ms in bf16) and **339.5 ms** on a 6-thread desktop CPU.

#### Tiny category (`Basin-Tiny`, `29.6M` parameters)

**Basin-Tiny is the best model in the tiny (`<= 30M`) category and is extremely
fast.** It has the lowest error on both NASA (`6 of 14` datasets won, 2.0%
lower nMASE than Timestral-28M) and the operational sensor benchmark (3.2%
lower than Timestral-28M), while running 37% faster than Timestral-28M and
Chronos-3 tiny in plain PyTorch — and roughly **18× faster** than Chronos-3
tiny once both use custom GPU kernels (`1.4 ms` vs `25.2 ms` under torch 2.14):

| Model | NASA nMASE (14 datasets) | Operational sensor nMASE (16 datasets) | Median time of one forecast (plain PyTorch, NASA) |
|---|---:|---:|---:|
| **Basin-Tiny** | **0.745** | **0.557** | 22.5 ms (GPU) / **1.3 ms** (custom kernels) |
| Timestral-28M | 0.760 | 0.576 | 35.6 ms (GPU) |
| Chronos-3 tiny | 0.764 | 0.586 | 36.4 ms (GPU) / 25.2 ms (Triton kernel) |
| TSFM-1-28M | 0.775 | 0.577 | 59.3 ms (GPU) |
| Simons-25M | 0.779 | 0.592 | **15.2 ms** (GPU) |
| Holt-Winters | 1.029 | 0.919 | 20.1 ms (CPU) |
| AutoTheta | 1.052 | 0.882 | 16.4 ms (CPU) |

The NASA datasets are on average hard to forecast: both classical models,
Holt-Winters and AutoTheta, score worse than the naive forecast on NASA and
fall far behind every time-series foundation model on both benchmarks.

Full per-dataset tables, quantile scores (`nCRPS`), validation results
(`val_add_v5`), and latency details are in the
[Basin-215M benchmark report](docs/benchmark_results/BASIN_215M_BENCHMARK.md),
the [Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md),
and the [operational sensor benchmark report](docs/benchmark_results/OPERATIONAL_BENCHMARK.md).

**One major downside: other models may have seen the data.** The NASA
datasets are popular and have popped up in many places online. Because we
use them as a benchmark, Basin was explicitly *not* trained on them, and
they played no part in designing its synthetic data. But the other TSFMs we
compare against often do not publish their full training data, so we cannot
rule out that they were trained on these datasets. If they were, their
scores are artificially inflated. Keep this in mind when comparing results.

**Why not fev-bench or GIFT-Eval?** The two best-known TSFM benchmarks,
[fev-bench](https://github.com/autogluon/fev) and
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval), have no
domain for operational data, meaning measurements of cyber-physical systems.
Some of their domains overlap a little, such as Energy or CloudOps, but
because real-world operational data is so scarce, it is not properly
represented in these benchmarks.

---

## Why a focus on short- to medium-term forecasting?

Many mainstream TSFMs forecast very long horizons, often more than 1,000
timesteps. That choice is not free.

Early in training, short-term and long-term accuracy improve together. Later
on they start to compete: the loss function either rewards accurate
short-term forecasts or accurate long-term ones, and gains at long horizons
can come at the cost of the short term. With an equally weighted loss over a
1,000+ step horizon, about **90% of the loss comes from steps 100 to 1,000**,
so training is dominated by the far future.

For most applications the near future is what matters. With daily data,
practitioners usually want to know what happens tomorrow, next week or next
month, not a year from now. Basin therefore forecasts **112 timesteps per
pass**, which covers most practical needs, and spends its capacity on making
those steps accurate.

You can still forecast as far ahead as you like. Beyond 112 steps, Basin
continues autoregressively: it treats its own forecast as if it were observed
data and forecasts the next block from there. That can work well, but errors
can build up from block to block, and Basin is not explicitly optimised for
those longer horizons.

Some uses don't need long horizons at all. In anomaly detection, for
example, the actual values are already known: you re-forecast the series
and look for places where the actuals deviate strongly from the forecast. A
horizon of 1,000+ steps adds nothing there.

## Architecture

Basin originally explored RWKV-7 (a linear-attention recurrent architecture)
in its earlier prototypes because of its promise for fast sequential
inference. When we developed and benchmarked **Basin-Tiny** head-to-head on
real operational sensor datasets, however, a **specialized multivariate
patch Transformer** consistently outperformed the recurrent designs —
particularly at combining historical covariates with the target series —
while reaching **1.0–1.3 ms** per forecast once paired with custom Triton
kernels and CUDA graphs.

Basin-Tiny (`29.62M` parameters) combines two components in the same
strictly causal coordinate frame:

- **Causal float64 `asinh` normalization & `p = 32` patching.** Operational
  sensors span more than 15 orders of magnitude and include sharp spikes and
  steep wear ramps. Basin-Tiny standardizes each series causally in float64
  and maps it through odd-symmetric `asinh` (linear near zero, logarithmic in
  the tails), packing up to 2,048 timesteps into at most 64 patch tokens plus
  explicit causal frame-change features.
- **12-layer multivariate Transformer (`29.46M` parameters).** Uses
  `d_model = 384`, 6 attention heads, SwiGLU (`d_ff = 992`), QK-RMSNorm,
  Value-Residual skip connections, sigmoid output gating, and **50% Partial
  RoPE** (leaving half of each head unrotated so distant repeating patterns
  match without positional decay). Every second layer runs **Causal
  SeriesPhase Cross-Variate Attention** across encoder and decoder tokens to
  align lagged relationships between covariates and the target.
- **Anchor-gated 41-quantile monotone head.** Predicts 41 Gaussian-spaced
  quantiles directly in `asinh` space using cumulative positive increments so
  quantiles can never cross, then decodes back to physical units via `sinh`
  and outputs the 9 standard quantiles (`0.1` to `0.9`).
- **`SurgicalCopyTrend` + `SafeQ` head (`0.15M` parameters).** A compact
  self-checked module that blends the Transformer forecast with exact
  repeating-pattern lookup (gated by both a calmness check and an in-context
  holdout check so it never injects jitter on noise) and local linear,
  damped, and strictly curvature-gated quadratic trends (`SafeQ`).

For the full mathematical specifications, diagrams, and implementation
details, see the
[Basin-Tiny technical architecture](docs/BASIN_TINY_ARCHITECTURE.md) and the
[Basin-215M (Medium) technical architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md)
(which scales the backbone to 16 layers / `d_model = 896`, adds bidirectional
global `asinh` normalization, `p = 16` patching with a multi-scale causal
conv stem, a strict-FP32 `LocalBoundaryHead`, and learnable per-head decoder
covariate gating `dec_self_bias`).

## Why this size?

Basin targets two practical model sizes rather than multi-billion-parameter
architectures:

- **Basin-Tiny (29.6M parameters):** built for applications where the
  **fastest possible inference** is required or for **edge deployments where
  storage and memory are limited**. It beats every published tiny-class TSFM
  on both the NASA benchmark and the operational sensor benchmark while
  running cleanly on a CPU (`70.9 ms`) and in roughly **1 ms** on a consumer
  GPU with its custom kernels.
- **Basin-215M (214.7M parameters):** provides **substantially higher
  forecasting accuracy** — beating every published medium- and large-class
  model including the `2.2×`-larger Chronos-3-base (`473M`) — while remaining
  **small enough to run on a modern CPU** (`339.5 ms` on 6 threads; `30.0 ms`
  in plain PyTorch on GPU) without requiring a dedicated GPU.

Significantly larger models (500M–1B+ parameters) are usually **GPU-only** in
practice, and going much bigger buys less than people expect. Forecast error
falls only as a power law of model size: research on time-series models finds
the same [power-law scaling with parameter count](https://arxiv.org/abs/2405.13867)
as is known from [language models](https://arxiv.org/abs/2001.08361). Each
further step in accuracy therefore needs a many times larger model, while
latency, memory use and deployment cost grow with every step. Focusing on
**29.6M** for edge/real-time speed and **214.7M** for higher CPU-viable
accuracy hits the practical sweet spot for operational systems.

For a fair comparison, our benchmarks evaluate each Basin size against
published TSFMs in its size class — Basin-Tiny against Timestral-28M,
Chronos-3 tiny (25M), TSFM-1-28M (26.9M) and Simons-25M (25.1M), and
Basin-215M against Chronos-3-small (156M), Timestral-209M, TSFM-1-224M,
Simons-178M and TimeH2O-v1 (108.8M), plus the larger Chronos-3-base (473M)
and Simons-297M.

## How is Basin trained?

Basin-Tiny is trained on a balanced **four-stream operational corpus** —
combining real sensor recordings with synthetic operational systems — through
three stages:

1. **Multi-origin pre-training on real + synthetic operational data.**
   The model trains across context lengths from 64 to 1,920 steps on a mix of
   **65,374 real operational tables from 92 licence-checked public sources**
   (bearings, machining, batteries, turbines, compressors, power electronics,
   process plants and spacecraft) together with three synthetic operational
   streams: **60,000 Basin structural causal model (SCM) tables**, on-the-fly
   **Coupled KernelSynth** Gaussian processes, and on-the-fly **Coupled
   Physics** dynamical and degradation generators. Strictly causal
   multi-origin decoding supervises up to four forecast origins per training
   window in one pass.
2. **Mixed-covariate mirror distillation & weight interpolation (WiSE-FT).**
   Operational covariates help strongly when coupled to the target, but can
   hurt when noisy or abruptly switching. We distill an internal four-model
   teacher consensus under both full-covariate and masked-covariate views
   into the single `29.6M` model, then interpolate weights with the Stage-1
   base checkpoint. This teaches Basin-Tiny to hedge noisy covariates in one
   standard forward pass — with no test-time ensembling.
3. **Frozen-backbone `SafeQ` head calibration.**
   The `29.46M` Transformer backbone is frozen and only the `0.15M`-parameter
   `SurgicalCopyTrend` + `SafeQ` head is calibrated so exact pattern copying
   and curvature-gated trends complement the backbone cleanly.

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
datasets Basin-Tiny is trained on — along with every held-out benchmark and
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
  Transformer backbone (`29.6M`), `SurgicalCopyTrend` + `SafeQ` head,
  training stages and inference backends
- [Basin-Tiny benchmark results](docs/benchmark_results/BASIN_TINY_BENCHMARK.md):
  per-dataset NASA PCoE (14 datasets), operational sensor benchmark summary,
  validation results and latency comparisons
- [Operational sensor benchmark](docs/benchmark_results/OPERATIONAL_BENCHMARK.md):
  full 16-dataset independent operational sensor benchmark report
- [Basin-Tiny latency report](docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md):
  how the custom Triton kernels and CUDA graph replay were built and verified
  across RTX 5070, RTX 4090 and RTX 5090
- [Training data & licences](docs/data_licenses/TRAINING_DATA.md) and
  [attributions](docs/data_licenses/ATTRIBUTIONS.md): every real and
  synthetic source trained on, plus strictly held-out benchmarks
- [Open issues](docs/OPEN_ISSUES.md)
- [Earlier RWKV-7 technical overview](docs/TECHNICAL_OVERVIEW.md):
  documentation of the earlier RWKV-7 research pipeline and shared synthetic
  data generator

The vendored RWKV source from earlier research keeps its upstream Apache-2.0
[license](third_party/rwkv-lm/LICENSE).
