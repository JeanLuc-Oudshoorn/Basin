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

Basin comes in three versions. They hold the same trained weights and, on the
same device, produce identical forecasts, bit for bit; they differ in what you
need to install and how fast they run. (The GPU runs in bf16 and the CPU in
float32, so a forecast made on the CPU differs slightly from the same forecast
made on the GPU.)

| Version | Requirements | Set-up effort | Platform | Median latency per forecast* |
|---|---|---|---|---|
| **Full custom** (`basin_tiny_full.py`) | `torch`, `triton` (the Triton kernels recorded as CUDA graphs; independent parts of the model run at the same time) | Moderate | NVIDIA GPU, Linux / WSL2 | 1.5 ms on GPU |
| **Triton** (`basin-tiny-triton`) | `torch`, `safetensors`, `triton` (custom Triton kernels; no `flash-linear-attention` needed) | Moderate | NVIDIA GPU, Linux / WSL2 | 3.3 ms on GPU |
| **Pure PyTorch** (`basin-rwkv7-pytorch`) | `torch`, `safetensors` | Minimal | CPU or GPU, any OS including Windows | 21.3 ms on GPU, 70.9 ms on CPU |

<sub>*Basin-Tiny (29.6M parameters). One forecast of the next 112 steps from a history of 64 to 2,048 steps
with 0 to 5 covariates, history in and quantiles out (transfers included), median of 120 real requests, on an RTX 5070
(WSL2, bf16) and, for the pure PyTorch version, on a Ryzen 5 7600X3D (Windows, fp32, 6 threads). The Triton version gives the
same forecasts as the pure PyTorch version, bit for bit. See the
[Basin-Tiny PyTorch latency report](docs/benchmark_results/BASIN_TINY_PYTORCH_LATENCY.md) and the
[Basin-Tiny Triton latency report](docs/benchmark_results/BASIN_TINY_TRITON_LATENCY.md); the full custom version gives the same forecasts too, bit for bit
([report](docs/benchmark_results/BASIN_TINY_FULL_LATENCY.md)).</sub>

If you just want to try Basin, use the **pure PyTorch** version. Switch to
the Triton or the full custom build when forecast latency matters.

### 1. Get the model

> **Coming soon:** the portable model folders will be published on Hugging
> Face. Each folder is self-contained: the weights (`model.safetensors`),
> `config.json` and a single Python file with the model code.

### 2. Install the dependencies

```bash
pip install torch safetensors                 # pure PyTorch version
pip install torch safetensors triton          # Triton version (Linux + NVIDIA GPU; the Linux builds of torch already bring triton)
```

### 3. Forecast

```python
import sys
import torch

sys.path.insert(0, "path/to/basin-rwkv7-pytorch")
from modeling_basin_pytorch import BasinPyTorch

model = BasinPyTorch.from_pretrained("path/to/basin-rwkv7-pytorch", device="cpu")

# [target series, time]; NaN marks missing values
context = torch.randn(1, 512).cumsum(-1)
# optional [covariate, time], on the same time axis
covariates = torch.randn(3, 512)

forecast = model.forecast(context, horizon=64, past_covariates=covariates)
forecast.point  # [target, horizon]: median forecast
forecast.quantiles  # [target, horizon, 9]: quantiles 0.1 to 0.9
```

For the Triton version, import `BasinTriton` from `modeling_basin_triton` and
load it on `device="cuda"`; the interface is the same. Both portable versions run in
the precision the model was trained and evaluated in (bfloat16, with float32
inside the recurrence). Pass `dtype=torch.float32` for full precision.

The full custom version is what the training and evaluation pipeline in this
repository uses. Its set-up (WSL2, CUDA, patched RWKV-7 kernels) is described
in the [RWKV-7 setup guide](docs/RWKV-7_setup/README_RWKV7_FAST_SETUP.md) and
the [technical overview](docs/TECHNICAL_OVERVIEW.md).

> **Note on model versions.** The portable versions currently contain the
> previous 500M-parameter Basin model, which forecasts 64 steps per pass
> (longer horizons are rolled out). The current model is a 220M-parameter
> RWKV-7/attention hybrid that forecasts 112 steps per pass; its portable
> exports will follow once it is fully trained.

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

Basin-Tiny has the lowest error of all seven, and it is also very fast.
Of the pretrained models, only Simons-25M is faster, and it scores
clearly worse (nMASE 4.5% higher). Basin-Tiny is almost as fast as
Holt-Winters, whose forecasts are worse than the naive forecast here.
The two classical models are faster on short histories (at 128 points or
fewer Basin-Tiny makes three model calls and takes about 63 ms, from 256
points on about 21.5 ms), but their time grows with the length of the
history: at 2,048 points Holt-Winters takes 39 ms and AutoTheta 247 ms.

Every model was timed the same way: one forecast per call, on an RTX 5070,
each model as its package ships it, with no custom kernels. Basin-Tiny's
optimised version (Triton kernels replayed as CUDA graphs) gives the same
forecasts, bit for bit, in a median of 1.5 ms (see the Quickstart).

The results per dataset, the quantile score (nCRPS), a second set of
held-out sensor data, and how the latency was measured are in the
[Basin-Tiny benchmark report](docs/benchmark_results/BASIN_TINY_BENCHMARK.md).

---

## What do you consider operational data?

Sensor data and other measurements from cyber-physical systems: machines,
plants and infrastructure where physical processes are monitored and
controlled by software. Think of temperatures, pressures, flows and vibration
in a factory, the compressor of a train, the pumps in a water network, or
the load on a power grid.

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

## Why only train on synthetic data?

**Licensing.** Training only on data we generate ourselves guarantees that
Basin never accidentally learns from a dataset whose license doesn't allow
it.

**Variety.** Real operational data does exist online, for example the
[MetroPT-3 dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
from the Porto metro. But such a dataset is a large amount of data from a
*single* cyber-physical system. To generalise broadly, a model needs data
from many *different* kinds of systems, and there are not many open-source
datasets of cyber-physical systems. Synthetic data solves this: Basin's
generator builds new structural causal models on the spot, each one a
different system with its own sensors, causal links, control loops,
episodes and faults.

**Availability.** The large bundled collections that do exist, such as
[GIFT-Eval Pretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain),
mix data from many domains. Filtering them down to only the operational
domain is challenging, because the origin and domain of a dataset are not
always clear.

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
- [Forecasting guide](docs/forecasting/FORECASTING.md): architecture and
  forecasting examples
- [Portable models report](docs/audits/2026-11-13/portable_models/REPORT.md):
  how the FLA and pure PyTorch versions were built and verified
- [Open issues](docs/OPEN_ISSUES.md)

The vendored RWKV source keeps its upstream Apache-2.0
[license](third_party/rwkv-lm/LICENSE).
