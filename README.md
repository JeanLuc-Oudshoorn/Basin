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
  while remaining CPU-viable (`13.0 ms` per forecast on GPU with its custom
  Triton kernels and CUDA graphs, `254 ms` on CPU) — **comfortably beating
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

Basin ships as one model per size, **Basin-Tiny** (29.6M parameters) and
**Basin-215M** (214.7M parameters). When you load either one, it runs the
fastest implementation your machine supports, and a check at load time makes
sure that implementation gives the same forecasts as plain PyTorch on the
same device. For Basin-215M that holds bit for bit on every GPU we tried (an
RTX 5070, a rented RTX 4090 and a rented RTX 5090) and on the CPU; for
Basin-Tiny it holds bit for bit on the GPU its kernels were written on (an
RTX 5070) and to 3 significant digits on other GPU types (see "Other GPU
types" below). There is nothing to choose and nothing extra to install:

| Your machine | What runs | Basin-Tiny: median time of one forecast* | Basin-215M: median time of one forecast* |
|---|---|---:|---:|
| NVIDIA GPU, Linux or WSL2 | custom Triton kernels, replayed as CUDA graphs | 1.3 ms (RTX 5070), 1.2 ms (RTX 4090), 1.0 ms (RTX 5090) | 13.0 ms (RTX 5070), 5.7 ms (RTX 4090), 6.2 ms (RTX 5090) |
| NVIDIA GPU, Windows | plain PyTorch on the GPU | 22.5 ms | 22.5 ms |
| CPU only, any operating system | plain PyTorch | 70.9 ms | 254 ms |

**With its custom Triton kernels and CUDA graph replay, Basin-Tiny is
extremely fast.** A forecast takes a median of 1.3 ms: about 15 times faster
than Holt-Winters (triple exponential smoothing, 20.1 ms) and about 12 times
faster than AutoTheta (16.4 ms), two classical forecasting methods that fit
a small statistical model to every series, and about 18 times faster than
Chronos-3 tiny with its own custom kernel (25.2 ms). It is also more accurate
than all three on the NASA benchmark (see [How is Basin benchmarked?](#how-is-basin-benchmarked)). The
classical methods were timed on the CPU, where they run.

**Basin-215M is the larger, more accurate model, and slower.** On the same
250 random NASA cases it takes a median of 12.8 ms on an RTX 5070 with these
techniques, against 31.9 ms for the code its benchmark scores were made with;
on a rented RTX 4090 it takes 5.7 ms (33.2 ms for that code) and on a rented
RTX 5090 6.2 ms (39.7 ms). A GPU is not required: on a 6-core desktop CPU a
forecast takes 254 ms. Matrix products are about three quarters of its time on
a GPU, and they are PyTorch's own calls, so the forecasts stay bit for bit
those of plain PyTorch.

<sub>*One forecast of the next 112 steps from 64 to 2,048 steps of history with 0 to 5 covariates, history in and
quantiles out (transfers included), batch size 1. RTX 5070 rows: median over the 4,985 cases of the NASA benchmark (measured under WSL2; the
plain-PyTorch rows were not timed on native Windows). RTX 4090 and RTX 5090 rows: median over 250 random NASA cases on rented machines (RunPod, AMD EPYC
CPUs, which issue GPU work more slowly than the desktop Ryzen; the RTX 5070 gives 12.8 ms for Basin-215M on the same 250 cases). CPU row: median of 120 real requests on a
Ryzen 5 7600X3D (float32, 6 threads). Basin-Tiny runs on the GPU in bf16 (the precision it was trained and evaluated in) and
on the CPU in float32, so a forecast made on the CPU differs slightly from the same forecast made on the GPU; Basin-215M runs in float32 everywhere. How the
kernels were built and verified: [Basin-Tiny latency report](docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md) and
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

Good to know:

- **Start-up.** Basin-Tiny loads in about 5 s and Basin-215M in about 9 s on
  our desktop. The very first start on a machine with an NVIDIA GPU under
  Linux or WSL2 takes longer: Triton compiles the custom GPU kernels for your
  GPU, once, and keeps them on disk for every later start (30 to 50 s for
  Basin-Tiny; 23 to 72 s for Basin-215M, depending on the CPU).
- **First requests of a history length.** Basin-Tiny's fast path records a CUDA
  graph for each new history length (about 70 ms, at most about 0.2 s, once).
  Basin-215M runs its first request of a history length in plain PyTorch
  (about 30 ms); its second takes about 0.4 s, because it builds the kernel
  plan of that length and records the graph; from the third on the graph is
  replayed. Call `model.warmup([256, 512, 1024], covariates=[0, 3])` at
  start-up to prepare the lengths you expect ahead of time. Graphs live in GPU
  memory (about 16 MB each for Basin-Tiny, 2 to 4 MB for Basin-215M) and
  cannot be saved to disk: they hold memory addresses of the process that
  recorded them.
- **Other GPU types.** Different GPU types round differently, plain PyTorch
  included, so a forecast made on one GPU type differs slightly from the same
  forecast made on another. *Basin-215M* does not depend on the GPU type: its
  matrix products are PyTorch's own calls and the kernels it adds only use
  IEEE arithmetic, so it gives the forecasts of plain PyTorch on that GPU,
  which the check at load time and the check of every new history length
  verify on yours (an implementation that does not pass is skipped for the
  next one). On a rented
  RTX 4090 and a rented RTX 5090 (250 random NASA cases each) all three
  implementations gave the research code's forecasts bit for bit, and the
  fast path ran at 5.7 ms and 6.2 ms per forecast. *Basin-Tiny's* kernels
  were written on an RTX 5070 and are bit for bit the same as plain PyTorch
  only there. On another GPU type the model checks every new history length
  against plain PyTorch on that GPU and uses the fast kernels when the typical
  forecast value agrees to 3 significant digits; that is how much plain
  PyTorch itself moves between GPU types. `model.exact` tells you which case
  you are in, and `load_model(path, tolerance=None)` asks for the same bits
  only. On the same RTX 4090 and RTX 5090 Basin-Tiny ran the fast path at
  1.2 ms and 1.0 ms per forecast, and the forecasts are effectively unchanged:
  nMASE 0.6065 on all three GPUs, and the error of a typical case moves by
  0.02%.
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

Models are grouped by size: **Tiny** (`<= 30M` parameters), **Medium**
(`100–250M`) and **Large** (`> 250M`); the two classical methods form a group
of their own. Within a group the models are sorted by NASA nMASE, and **bold**
marks the best score in a group.

| Model | Group | NASA nMASE (14 datasets) | Operational sensor nMASE (16 datasets) | Median time of one forecast |
|---|---|---:|---:|---:|
| **Basin-Tiny** (29.6M) | Tiny | **0.745** | **0.557** | 22.5 ms (plain PyTorch) / **1.3 ms** (custom kernels) |
| Timestral-28M (28M) | Tiny | 0.760 | 0.576 | 35.6 ms |
| Chronos-3 tiny (25M) | Tiny | 0.764 | 0.586 | 36.4 ms (plain PyTorch) / 25.2 ms (Triton kernel) |
| TSFM-1-28M (26.9M) | Tiny | 0.775 | 0.577 | 59.3 ms |
| Simons-25M (25.1M) | Tiny | 0.779 | 0.592 | 15.2 ms |
| **Basin-215M** (214.7M) | Medium | **0.713** | **0.542** | 22.5 ms (plain PyTorch) / **13.0 ms** (custom kernels) |
| Chronos-3-small (156M) | Medium | 0.732 | 0.563 | – |
| Timestral-209M (209M) | Medium | 0.738 | 0.549 | – |
| Simons-178M (178M) | Medium | 0.767 | 0.574 | – |
| TSFM-1-224M (224M) | Medium | 0.770 | 0.570 | – |
| TimeH2O-v1 (108.8M) | Medium | 0.773 | 0.561 | – |
| Chronos-3-base (473M) | Large | **0.726** | **0.555** | – |
| Simons-297M (297M) | Large | 0.771 | 0.580 | – |
| Holt-Winters | Classical | **1.029** | 0.919 | 20.1 ms (CPU) |
| AutoTheta | Classical | 1.052 | **0.882** | 16.4 ms (CPU) |

<sub>Median time of one forecast over the 4,985 cases of the NASA benchmark (64 to 2,048 steps of history, 0 to 5
covariates, one case per call, batch size 1, history in and quantiles out) on an RTX 5070. Plain PyTorch on the GPU
unless noted: Basin-Tiny in bf16, the precision it was trained and evaluated in, Basin-215M and the published models in
float32. "Custom kernels" are Basin's Triton kernels replayed as CUDA graphs (Basin-Tiny: 1.3 ms under torch 2.12, 1.4 ms
under torch 2.14; Basin-215M: torch 2.12) and, for Chronos-3 tiny, its own Triton kernel (torch 2.14). Holt-Winters and AutoTheta run on one CPU
core. A dash means the model was not timed.</sub>

**Basin-Tiny is the most accurate Tiny model and, as shipped, the fastest.** It
has the lowest error in its group on both NASA (`6 of 14` datasets won, 2.0%
lower nMASE than Timestral-28M) and the operational sensor benchmark (3.2% lower
than Timestral-28M). In plain PyTorch it takes about 37% less time than
Timestral-28M and Chronos-3 tiny, and with its custom Triton kernels and CUDA
graphs it is roughly **18× faster** than Chronos-3 tiny with its own custom
kernel (`1.4 ms` vs `25.2 ms` under torch 2.14). Only Simons-25M is faster in
plain PyTorch (`15.2 ms`), at a higher error (`0.779` against `0.745` on NASA).

**Basin-215M is the best model overall.** It is first on both nMASE and nCRPS
on both benchmarks, ahead of every other model including the `2.2×`-larger
**Chronos-3-base (`473M`)**, and it is the best model on the most datasets on
both NASA (`5 of 14`) and the operational sensor benchmark (`5 of 16`).
Excluding the larger (`>250M`) models to compare strictly within the medium
(`100–250M`) category widens the lead even further (`2.7%` below Chronos-3-small
and `3.5%` below Timestral-209M on NASA, best on `6 of 14` NASA datasets and
`6 of 16` operational sensor datasets).

**The trade-off is speed.** Basin-215M is slower than Basin-Tiny: with its
custom kernels it takes `13.0 ms` per forecast on an RTX 5070 (about `6 ms` on
an RTX 4090 or RTX 5090), against `1.3 ms` for Basin-Tiny; in plain PyTorch the
two take about the same, `22.5 ms`. Basin-Tiny is aimed at edge applications
and at the fastest possible inference. Basin-215M is the mainstream model: more
accurate, and still small enough to run on a CPU or a PC without a GPU
(`254 ms` on a 6-thread desktop CPU).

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
kernels and CUDA graphs. **Basin-215M** scales the same design up.

Both models are built from the same four components, in the same `asinh`
coordinate frame:

- **Float64 `asinh` normalization & patching.** Operational sensors span more
  than 15 orders of magnitude and include sharp spikes and steep wear ramps.
  Both models standardize each series in float64 and map it through
  odd-symmetric `asinh` (linear near zero, logarithmic in the tails), packing
  up to 2,048 timesteps into patch tokens (at most 64 tokens of `p = 32` steps
  in Basin-Tiny, at most 128 tokens of `p = 16` steps in Basin-215M) plus
  explicit frame-geometry features.
- **Multivariate Transformer.** Basin-Tiny has 12 layers (`d_model = 384`, 6
  attention heads, SwiGLU `d_ff = 992`, `29.46M` parameters), Basin-215M has 16
  layers (`d_model = 896`, 14 heads, `d_ff = 2,560`, `214.54M` parameters). Both
  use QK-RMSNorm, Value-Residual skip connections, sigmoid output gating, and
  **50% Partial RoPE** (leaving half of each head unrotated so distant
  repeating patterns match without positional decay). Every second layer runs
  **SeriesPhase Cross-Variate Attention** across encoder and decoder tokens to
  align lagged relationships between covariates and the target (6 layers,
  causal, in Basin-Tiny; 8 layers, over the full context, in Basin-215M).
- **Anchor-gated 41-quantile monotone head.** Predicts 41 Gaussian-spaced
  quantiles directly in `asinh` space using cumulative positive increments so
  quantiles can never cross, then decodes back to physical units via `sinh`
  and outputs the 9 standard quantiles (`0.1` to `0.9`).
- **`SurgicalCopyTrend` + `SafeQ` head** (`0.15M` parameters in Basin-Tiny,
  `0.18M` in Basin-215M). A compact self-checked module that blends the
  Transformer forecast with exact repeating-pattern lookup (gated by both a
  calmness check and an in-context holdout check so it never injects jitter on
  noise) and local linear, damped, and strictly curvature-gated quadratic
  trends (`SafeQ`).

**What Basin-215M changes.** Basin-215M is about `7.2×` larger than Basin-Tiny
and refines the design in four ways:

- **One bidirectional global frame.** Basin-Tiny normalizes causally with
  running statistics, which makes the scale drift from patch to patch on long
  histories. Basin-215M puts the whole history in one global float64 `asinh`
  frame and attends bidirectionally across it.
- **Finer patches and a convolutional stem.** `p = 16` patches, a multi-scale
  causal convolutional stem and a `LastPatchSkip` path resolve short histories
  natively, so Basin-215M makes one model call at every history length, where
  Basin-Tiny makes three for histories of 128 steps or fewer.
- **A strict-FP32 `LocalBoundaryHead`** predicts the first 16 forecast steps in
  a local step-scale frame anchored to the last observed value, so smooth
  series keep their precision at the start of the forecast.
- **Learnable per-head decoder covariate gating (`dec_self_bias`)** replaces
  hard decoder covariate isolation: early layers stay conservative to block
  distractor noise, deep layers open up to let driving covariates in.

For the full mathematical specifications, diagrams, and implementation
details, see the
[Basin-Tiny technical architecture](docs/BASIN_TINY_ARCHITECTURE.md) and the
[Basin-215M (Medium) technical architecture](docs/BASIN_MEDIUM_ARCHITECTURE.md).

## Why this size?

Basin targets two practical model sizes rather than multi-billion-parameter
architectures:

- **Basin-Tiny (29.6M parameters), for the edge:** built for applications where
  the **fastest possible inference** is required or for **edge deployments
  where storage and memory are limited**. It beats every published tiny-class
  TSFM on both the NASA benchmark and the operational sensor benchmark while
  running cleanly on a CPU (`70.9 ms`) and in roughly **1 ms** on a consumer
  GPU with its custom kernels.
- **Basin-215M (214.7M parameters), the mainstream model:** provides
  **substantially higher forecasting accuracy** — beating every published
  medium- and large-class model including the `2.2×`-larger Chronos-3-base
  (`473M`) — while remaining **small enough to run on a modern CPU or a PC
  without a dedicated GPU** (`254 ms` on 6 CPU threads;
  `13.0 ms` on a GPU with its custom kernels).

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

Both models are trained on a balanced **operational corpus** that combines real
sensor recordings with synthetic operational systems, through three stages. The
recipe is the same in outline; Basin-215M uses more data and a larger set of
teachers:

1. **Multi-origin pre-training on real + synthetic operational data.**
   The models train across context lengths from 64 steps up to 1,920
   (Basin-Tiny) or 2,048 (Basin-215M) steps on a mix of real operational tables
   from licence-checked public sources (bearings, machining, batteries,
   turbines, compressors, power electronics, process plants and spacecraft) and
   synthetic operational streams.
   - **Basin-Tiny** (`31M` cumulative origins): **65,374 real operational
     tables from 92 sources** together with three synthetic streams:
     **60,000 Basin structural causal model (SCM) tables**, on-the-fly
     **Coupled KernelSynth** Gaussian processes, and on-the-fly **Coupled
     Physics** dynamical and degradation generators. Strictly causal
     multi-origin decoding supervises up to four forecast origins per training
     window in one pass.
   - **Basin-215M** (more than `37M` cumulative origins over its successive
     pre-training runs): **106,760 real operational tables from 167 sources**
     (adding, among others, battery cycling, drone flight telemetry and tandem
     welding), **350,000 Basin SCM tables**, a curated pool of 13,196
     multivariate tables from ten operational families, and on-the-fly
     physics and stochastic generators (eight families of machinery physics,
     KernelSynth, coupled and switching systems).
2. **Distillation & weight interpolation (WiSE-FT).**
   - **Basin-Tiny: mixed-covariate mirror distillation.** Operational
     covariates help strongly when coupled to the target, but can hurt when
     noisy or abruptly switching. We distill an internal four-model teacher
     consensus under both full-covariate and masked-covariate views into the
     single `29.6M` model, then interpolate weights with the Stage-1 base
     checkpoint. This teaches Basin-Tiny to hedge noisy covariates in one
     standard forward pass — with no test-time ensembling.
   - **Basin-215M: truth-gated multi-teacher distillation.** Seven teachers —
     two of Basin's own models (Basin-Tiny and an earlier Basin-215M
     checkpoint) and five published models (Chronos-3-base, Chronos-3-small,
     Timestral-209M, TimeH2O-v1 and TSFM-1-224M) — provide the targets for
     `180,174` strictly clean training windows, truth-gated against each
     window's real continuation and built so that large, fast movements are
     never flattened. The final training run (`12,000` steps) is followed by a
     WiSE-FT weight interpolation of two of its checkpoints.
3. **Frozen-backbone `SafeQ` head calibration.**
   The Transformer backbone (`29.46M` parameters in Basin-Tiny, `214.54M` in
   Basin-215M) is frozen and only the `SurgicalCopyTrend` + `SafeQ` head
   (`0.15M` and `0.18M` parameters) is calibrated, for `2,100` and `2,400`
   steps, so exact pattern copying and curvature-gated trends complement the
   backbone cleanly.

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
  Transformer backbone (`29.6M`), `SurgicalCopyTrend` + `SafeQ` head,
  training stages and inference backends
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
- [Training data & licences](docs/data_licenses/TRAINING_DATA.md) and
  [attributions](docs/data_licenses/ATTRIBUTIONS.md): every real and
  synthetic source trained on, plus strictly held-out benchmarks
- [Open issues](docs/OPEN_ISSUES.md)
- [Earlier RWKV-7 technical overview](docs/TECHNICAL_OVERVIEW.md):
  documentation of the earlier RWKV-7 research pipeline and shared synthetic
  data generator

The vendored RWKV source from earlier research keeps its upstream Apache-2.0
[license](third_party/rwkv-lm/LICENSE).
