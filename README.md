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
utility loads, and similar data from running systems. It is built on
**RWKV-7**, a linear-attention architecture, and is tuned for one thing in
particular: **lightning fast, accurate short- to medium-term forecasts**.

You give Basin the recent history of one or more series, optionally with
related covariates, and it returns probabilistic forecasts (a median plus
nine quantiles) without any per-dataset training.

The technical documentation (architecture, training pipeline, synthetic data
generator, benchmarks and audits) lives in [`docs/`](docs/). Start with the
[technical overview](docs/TECHNICAL_OVERVIEW.md).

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
than all three on the NASA benchmark (see [Benchmarking](#benchmarking)). The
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

The training and evaluation pipeline of the larger RWKV-7 Basin models is
described in the [technical overview](docs/TECHNICAL_OVERVIEW.md).

## Benchmarking

Our primary benchmark is the
[data set repository of NASA's Prognostics Center of Excellence (PCoE)](https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/):
fourteen datasets of real measurements from batteries, bearings, a milling
machine, turbofan engines, power transistors, capacitors, composites,
riveted joints and a satellite power system, 4,985 forecasting cases in
all. We chose it because NASA is a world leader in engineering
cyber-physical systems, because the datasets were collected for
prognostics (predicting future outcomes, which is what a forecast does),
and because a diverse collection that we did not assemble ourselves cannot
be cherry-picked. None of it was used for training.

The score is **nMASE**: the error of the median forecast divided by the
error of the naive forecast (the last value carried forward), averaged so
that every dataset counts the same. **Lower is better; below 1 beats the
naive forecast.** Basin-Tiny (29.6 million parameters) against the
published models of the same size and two classical models:

| Model | nMASE (lower is better) | Median time of one forecast |
|---|---:|---:|
| **Basin-Tiny** | **0.745** | 22.5 ms (GPU) |
| Timestral-28M | 0.760 | 35.6 ms (GPU) |
| Chronos-3 tiny | 0.764 | 36.4 ms (GPU) |
| TSFM-1-28M | 0.775 | 59.3 ms (GPU) |
| Simons-25M | 0.779 | 15.2 ms (GPU) |
| Holt-Winters | 1.029 | 20.1 ms (CPU) |
| AutoTheta | 1.052 | 16.4 ms (CPU) |

Basin-Tiny has the lowest error of all seven. Against the next-best
time-series foundation model, Timestral-28M, its nMASE is clearly better
(0.745 against 0.760, 2.0% lower), and its median forecast is much faster
(22.5 ms against 35.6 ms, 37% less time).

The NASA datasets are on average hard to forecast. Both classical
models, Holt-Winters and AutoTheta, score worse than the naive forecast
and fall far behind the time-series foundation models. This shows that
on operational data, pretrained knowledge can make a significant
difference.

Every model was timed the same way: one forecast per call, on an RTX 5070,
with no custom kernels, so that the models are compared like for like.
With custom kernels, Basin-Tiny as you download it (Triton kernels replayed
as CUDA graphs) gives the same forecasts, bit for bit, in a median of 1.4 ms;
Chronos-3 tiny, whose own Triton kernel switches on from torch 2.14, takes
25.2 ms under the same torch, about 18 times as long.

**A second, self-assembled operational benchmark.** With fourteen datasets,
NASA's collection is a modest sample. To check that the result holds on more
data, we assembled a second benchmark: sixteen public recordings of
machining, motors, pumps, turbines, drives, batteries and a building, from
other laboratories and companies, 4,330 forecasting cases. We gathered them
in one search after Basin-Tiny had finished training, built the cases with
the same code as for NASA, and ran the benchmark once. Because we assembled
it ourselves, it supports the NASA benchmark rather than replacing it.

| Model | nMASE, NASA (14 datasets) | nMASE, operational (16 datasets) |
|---|---:|---:|
| **Basin-Tiny** | **0.745** | **0.557** |
| Timestral-28M | 0.760 | 0.576 |
| Chronos-3 tiny | 0.764 | 0.586 |
| TSFM-1-28M | 0.775 | 0.577 |
| Simons-25M | 0.779 | 0.592 |
| Holt-Winters | 1.029 | 0.919 |
| AutoTheta | 1.052 | 0.882 |

The two benchmarks agree: Basin-Tiny has the lowest error on both, 3.2%
below Timestral-28M on the operational benchmark (2.0% on NASA), and it is
again about 36% faster than Timestral-28M.

The results per dataset, the quantile score (nCRPS), the validation set,
and how the latency was measured are in the
[Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md);
the operational benchmark in full is in
[OPERATIONAL_BENCHMARK.md](docs/benchmark_results/OPERATIONAL_BENCHMARK.md).

---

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

**Capacity spent elsewhere is accuracy lost.** A model of fixed size (TSFMs
are often around 200M parameters) can only learn so much. When it has to
learn every domain, patterns from different domains [compete for the same
parameter space](https://arxiv.org/pdf/2605.29548), and the rare, complex
behaviour of any single domain gets crowded out. Capacity spent on domains
you never forecast is a direct opportunity cost in accuracy on the one you
do. Focusing on one domain leaves room for exactly those rare and difficult
cases: process upsets, equipment cycling, control-loop behaviour and sensor
faults.

**Other domains can even make the model worse.** Recent research from
Microsoft, [*Does Cross-Domain Pre-Training Truly Help Time Series
Foundation Models?*](https://www.microsoft.com/en-us/research/publication/does-cross-domain-pre-training-truly-help-time-series-foundation-models/),
finds that cross-domain pre-training can cause **negative transfer**. So the
cost is not just wasted capacity: data from other domains can actively hurt
performance on the domain you care about.

**A specialist, not a generalist.** Mainstream models such as Chronos-2 and
Timestral behave like general-purpose large language models, while Basin is
closer to a *small* language model specialised for one field.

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

## Why the RWKV-7 architecture?

Almost every mainstream TSFM is a transformer. Basin is built on RWKV-7, a
linear-attention (recurrent) architecture, for four reasons. If you want to
learn more about RWKV-7 itself, see the official
[RWKV-LM project](https://github.com/BlinkDL/RWKV-LM) and the paper,
[*RWKV-7 "Goose" with Expressive Dynamic State Evolution*](https://arxiv.org/abs/2503.14456).

**It is a recurrent neural network at heart.** Under the hood, RWKV-7 is an
RNN: it reads a sequence one step at a time and carries what it has seen
forward in a state. RNNs were originally developed as an adaptation of
general deep neural networks precisely to handle sequential data, and time
series are a prime example of such data. RWKV-7 keeps that natural fit, but
unlike older RNNs, which had to be trained step by step and were hard to
scale, it can be trained in parallel like a transformer.

**It is strong at short-range prediction.** In private language-modelling
experiments, RWKV-7 was very competitive with a modern transformer on
short-range prediction accuracy, and fell behind only on longer-range
prediction (see
[*Transformer++ versus linear/recurrent language models*](docs/linear_attention_models_experiment_report.pdf)).
[Other research](https://arxiv.org/abs/2610.12883) reached a similar
conclusion. That profile fits a model that focuses on short- to
medium-term forecasts.

**It is fast at inference.** Linear attention processes a sequence in linear
time with a fixed-size state, rather than attending over the whole history
at every step. That helps with forecast latency, which is where TSFMs are
weakest.

**It is an open question worth testing.** Part of the motivation is
personal interest: Basin is also a benchmark of how a linear-attention
architecture compares with the transformers that dominate today's TSFMs.
The current model is a hybrid that keeps RWKV-7 as its backbone and adds a
small amount of attention across time and across variables. See the
[220M hybrid architecture notes](docs/model_training/HYBRID_220M_2026-11-15.md).

## Why 221M parameters?

Basin has 221 million parameters. That is large enough to forecast with
high accuracy, yet small enough to run on a CPU. A GPU brings a clear
benefit, with much lower latency (about 6 ms per forecast on an RTX 5070),
but you can run Basin without one, for example with the pure PyTorch
version.

Going much bigger buys little. Forecast error falls only as a power law of
model size: research on time-series models finds the same
[power-law scaling with parameter count](https://arxiv.org/abs/2405.13867)
as is known from [language models](https://arxiv.org/abs/2001.08361). Each
further step in accuracy therefore needs a many times larger model, while
latency and memory use grow with every step. These are diminishing returns.

For a fair comparison, our benchmarks compare Basin with TSFMs of similar
size: Timestral (209M), Chronos-2 (119M) and TimeH2O (109M).

## How is Basin trained?

Basin is trained in three rounds. Each uses less data than the one before,
and that data is closer to real operational data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/model_training/figures/training_rounds_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/model_training/figures/training_rounds_light.png">
  <img src="docs/model_training/figures/training_rounds_light.png" alt="Basin's three training rounds and the cumulative tokens per parameter after each epoch">
</picture>

**Round 1: broad synthetic pre-training.** Foundation models need massive
amounts of pre-training, so Basin's base is about 11 million synthetic
tables (3 epochs, about 40 tokens per parameter). Each table comes from a
broad generator as a structural causal model: a causal graph of drivers,
sensors and outcomes, built to cover as many kinds of operational behaviour
as possible.

**Round 2: a generator tuned against real data.** We collected a variety of
real operational datasets and trained a classifier to tell real tables from
synthetic ones. Wherever it could confidently spot a synthetic table, the
generator was missing something; we worked out what, and added it. The
improved generator supplied another 3.7 million tables (3 epochs).

**Round 3: annealing on real data.** The final stage runs 4 epochs on about
66,000 real tables from roughly 35 real-world processes, while the learning
rate decays to zero. Especially for smaller models, such a final stage on
high-quality data can improve model quality considerably. Every dataset was
licence-checked; see the [attributions](docs/data_licenses/ATTRIBUTIONS.md).

**Why not use only real data?** Plenty of economic and financial time series
are available online, but real operational data is scarce, and even much of
what you find is itself simulated. Every real dataset also needs a licence
check before it can be used. And even a large real dataset measures only a
single process, while a foundation model needs data on many different
processes. A generator can build a new system for every table.

**Transparency.** Basin is built to be as transparent as possible. The
[attribution page](docs/data_licenses/ATTRIBUTIONS.md) points to the exact datasets Basin is trained on, not just to the
general repositories they come from, and the full code for data generation
and training is available in this repository.

Over all three rounds Basin sees roughly 12 billion tokens, about 54 tokens
per parameter (a token is a patch of 16 values of one series). Read more in
[how Basin is trained](docs/TRAINING_PROCEDURE.md).

## How is Basin benchmarked?

Basin's main benchmark is the collection of datasets from NASA's
[Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
(PCoE). We use every dataset available for download there except Algae
Raceway, which is a biological rather than an operational dataset: 12
datasets in total, covering batteries, bearings, a milling machine, turbofan
engines, power transistors, capacitors and composite materials. The results
are on the [NASA benchmark page](docs/benchmark_results/NASA_PROGNOSTICS.md).

We chose these datasets for three reasons:

1. **Quality and real-world relevance.** The datasets are curated by NASA,
   so they are of high quality, unlike data from a relatively unknown
   source. And because they belong to a prognostics centre, accurate
   forecasts on this kind of data have real-world applications.
2. **Variety.** Twelve different datasets mean that we measure performance
   across a diverse set of data within the operational domain.
3. **Reproducibility.** The data is publicly available, so anyone can
   reproduce the results.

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

## Why is the project named Basin?

It is a loose analogy to a *data lake*. A TSFM's real competitive advantage
is its training data: the key is to train on a wide variety of the typical
cases *and* the rare, unusual ones that the model may come across in real
life within its domain. A basin is narrow compared with a lake but deep, and
that depth stands for the depth of the training data within one domain.

---

## Learn more

- [Technical overview](docs/TECHNICAL_OVERVIEW.md): repository layout,
  runtime environment, synthetic data generation, training and evaluation
- [How Basin is trained](docs/TRAINING_PROCEDURE.md): the three training
  rounds and the data behind each
- [NASA benchmark results](docs/benchmark_results/NASA_PROGNOSTICS.md): how
  Basin compares with other TSFMs and classical methods on NASA's datasets
- [Forecasting guide](docs/forecasting/FORECASTING.md): architecture and
  forecasting examples
- [Portable models report](docs/audits/2026-11-13/portable_models/REPORT.md):
  how the FLA and pure PyTorch versions were built and verified
- [Open issues](docs/OPEN_ISSUES.md)

The vendored RWKV source keeps its upstream Apache-2.0
[license](third_party/rwkv-lm/LICENSE).
