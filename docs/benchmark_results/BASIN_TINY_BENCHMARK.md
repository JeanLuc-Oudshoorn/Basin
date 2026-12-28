# Basin-Tiny — Benchmark Results (tiny category, `<= 30M` parameters)

**Date:** 2026-12-17; section 2 (operational sensor benchmark) added on 2026-12-20; section 3 (validation set) updated on 2026-12-22 to `val_add_v5` (15 sources, adding `alfa` to Group B).
**Model:** Basin-Tiny (`bn_v13_v11a_safeq_head`, checkpoint `champion_v13_v11a_safeq.pt`, 29,617,142 parameters).
The architecture is described in [BASIN_TINY_ARCHITECTURE.md](../BASIN_TINY_ARCHITECTURE.md).
**Compared with:** Timestral-28M (`mistralai/Timestral-28M`) and Chronos-3 tiny (`amazon/chronos-3-tiny`), the
two published models of the same size class; also with two further published models of that class,
TSFM-1-28M (CelMind, `CelMind/predict-ai-tsfm-1`, revision `tsfm-1-28m-v1`) and Simons-25M (Abel AI Lab,
`abel-lab/Simons-25M`), and with two classical models, Holt-Winters and AutoTheta (added 2026-12-18 on NASA,
2026-12-19 on the validation set).

Basin-Tiny is built for one job: forecasting **sensor measurements of cyber-physical systems** — bearings, milling
and other machine tools, batteries and power electronics, thermal and fluid processes, structures under fatigue.
All the benchmarks below consist of exactly that kind of data.

## Why NASA's PCoE data is our primary benchmark

The fourteen NASA datasets come from the
[data set repository of NASA's Prognostics Center of Excellence (PCoE)](https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/)
at NASA Ames. We chose them as Basin's primary benchmark for three reasons:

1. **Quality and realism.** In the engineering of cyber-physical systems, NASA is a world leader; it is literally
   engaged in rocket science. The PCoE datasets are of high quality and represent real data that NASA works with.
2. **Used as intended.** As the name says, a *prognostics* center collects these datasets for prognostics:
   predicting future outcomes. That is exactly what we use them for, so we know we use the datasets as intended.
3. **Diverse, and not chosen by us.** The collection is coherent but comes from diverse sources: batteries,
   bearings, a milling machine, turbofan engines, power transistors, capacitors, composites, riveted joints and a
   satellite power system. That diversity tests a time-series foundation model on the varied inputs of the
   operational domain, which is how Basin is meant to be used. A collection of operational datasets that we
   assembled ourselves could have been cherry-picked. Taking the NASA PCoE datasets as our primary benchmark
   excludes that risk.

**Which datasets.** The repository lists 21 datasets. Algae Raceway is the only one we chose not to use; apart from
it, we used every dataset we could obtain that is long enough to forecast. That gives fourteen:

- **Used (14):** every dataset with a direct download link on the repository page, plus the ones we found elsewhere
  online, on NASA's open data portal (data.nasa.gov): small satellite power (16) and lap joint fatigue cracks
  (18).
- **Left out by choice (1):** Algae Raceway (number 1). As its description says, it was recorded by the Exobiology
  group at NASA Ames; it is a biology dataset rather than an operational one.
- **Too short (1):** Capacitor Electrical Stress-2 (number 14), found on data.nasa.gov, holds only 11 readings per
  capacitor, too few for a forecast.
- **Not available (5):** PHM08 challenge (7), Trebuchet (9), CNC milling machine (19), anemometer (20) and
  accelerated battery life testing (21). The repository offers no data download for them or the link is dead.

The full list is on the repository page linked above.

## How to read the numbers

- **nMASE** (leading metric) judges the median forecast. Per case, the mean absolute error is divided by the
  typical step of the history (MASE). Per dataset, the mean MASE of a model is divided by the mean MASE of the
  naive forecast (last value carried forward) on the same cases.
- **nCRPS** judges the 10%–90% quantiles: the pinball loss averaged over the nine levels, scaled and divided by
  the naive forecast's score in the same way.
- **Lower is better; below 1 beats the naive forecast.** The **overall** score is the geometric mean over the
  datasets, so every dataset counts the same, whatever its number of cases.
- Every case: forecast 112 points ahead from 64 to 2,048 points of history. Up to five other sensors of the same
  recording come along as covariates, history only (no model sees future covariate values).
- Basin-Tiny runs as one model with one setting for every case: covariates on, no ensemble, no per-dataset
  tuning.
- **Bold** marks the best model on a row of a table, among the models of that table. The "Best" column names the
  best model on nMASE.

## All three test sets are held out from training

None of the NASA datasets, the operational sensor benchmark's datasets or the validation sources were trained on. No table
from any of them is in Basin-Tiny's training data.

They differ in how they were used:

- **NASA prognostics benchmark — strictly held out.** It was used only to report a result. Before each NASA run,
  the checkpoint and inference setting to be scored were fixed in writing.
- **Operational sensor benchmark — strictly held out.** It was put together after Basin-Tiny was finished, run
  once with settings fixed in writing beforehand, and used only to report a result.
- **Validation set — held out from training, but used for development.** We looked at its scores repeatedly to
  choose between checkpoints, data mixes and inference settings. Its numbers are therefore somewhat optimistic for
  Basin-Tiny, because they were the ones we steered by. The NASA and operational sensor benchmarks are the unbiased tests.

---

## 1. NASA prognostics benchmark (14 datasets, 4,985 cases)

Real measurements from the NASA Prognostics Data Repository: batteries, bearings, a milling machine, turbofan
engines on the test stand and in flight, power transistors, capacitors, composite coupons, riveted joints and a
satellite power system, most run until they fail. How the benchmark is built: [src/14_nasa_benchmark/README.md](../../src/14_nasa_benchmark/README.md).

### Overall

**nMASE** (median forecast):

| Model | Parameters | nMASE | Datasets won (nMASE) |
|---|---:|---:|---:|
| **Basin-Tiny** | 29.6M | **0.7449** | **6 of 14** |
| Timestral-28M | 28M | 0.7600 | 1 of 14 |
| Chronos-3 tiny | 25M | 0.7638 | 5 of 14 |
| TSFM-1-28M | 26.9M | 0.7747 | 1 of 14 |
| Simons-25M | 25.1M | 0.7786 | 0 of 14 |
| Holt-Winters | – | 1.0294 | 1 of 14 |
| AutoTheta | – | 1.0515 | 0 of 14 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | nCRPS |
|---|---:|---:|
| **Basin-Tiny** | 29.6M | **0.6672** |
| Chronos-3 tiny | 25M | 0.6720 |
| Timestral-28M | 28M | 0.6731 |
| Simons-25M | 25.1M | 0.6884 |
| TSFM-1-28M | 26.9M | 0.6953 |
| AutoTheta | – | 1.0152 |
| Holt-Winters | – | 1.0489 |

The median time of one forecast of every model is in its own table below the results:
[Median time of one forecast](#median-time-of-one-forecast).

Basin-Tiny's overall nMASE is 2.0% lower than Timestral-28M's and 2.5% lower than Chronos-3 tiny's; its nCRPS is
0.9% and 0.7% lower. Against the two further published models, its nMASE is 3.9% lower than TSFM-1-28M's and 4.3%
lower than Simons-25M's, its nCRPS 4.0% and 3.1% lower. Both classical models are slightly worse than the naive
forecast overall.

How the four models added on 2026-12-18 were run:

- **TSFM-1-28M and Simons-25M** through their own packages with their default settings (`predictai-tsfm` at GitHub
  commit `b5f1a7a`, `simons-forecasting` 0.1.4, both in float32), as Timestral-28M and Chronos-3 tiny are.
  TSFM-1-28M takes the covariates as its past covariates. Simons-25M ignores covariates that are known for the
  history only, so the covariates were given as further variates of one multivariate series, forecast together,
  and the target's forecast was scored (decided before the first NASA score).
- **Holt-Winters and AutoTheta** are the classical models of stage 14 (`src/14_nasa_benchmark/classical_models.py`):
  the target alone, fitted anew to every history, on the CPU. Their nMASE agrees with stage 14's NASA report (1.033
  and 1.062 there). Their nCRPS differs from that report (0.851 and 0.822 there) because this document divides by
  the naive forecast as a single value at every quantile, stage 14 by a naive forecast with random-walk bands; each
  document uses one convention for every model.
- TSFM-1's code and weights are under CC BY-NC 4.0 (non-commercial); Simons-25M's weights under OpenMDW-1.1.

### Per dataset

**nMASE:**

| Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8785** | 0.9010 | 0.9040 | 0.9148 | 0.9199 | 0.9988 | 1.0154 | Basin-Tiny |
| battery_hirf | 400 | 0.8909 | 0.8810 | 0.8585 | 0.8848 | 0.8894 | **0.8537** | 1.0719 | Holt-Winters |
| battery_random_walk | 400 | **0.9625** | 0.9634 | 0.9639 | 0.9682 | 0.9663 | 0.9814 | 0.9962 | Basin-Tiny |
| bearings_ims | 400 | 0.6966 | 0.6903 | **0.6888** | 0.6921 | 0.6890 | 0.8299 | 0.8303 | Chronos-3 tiny |
| capacitor_stress | 400 | **0.8503** | 0.9585 | 0.9187 | 0.9676 | 0.9551 | 0.9995 | 1.2872 | Basin-Tiny |
| composites | 400 | **0.5217** | 0.5420 | 0.5805 | 0.6116 | 0.5689 | 1.9824 | 1.0467 | Basin-Tiny |
| femto_bearing | 400 | 0.7661 | 0.7663 | **0.7531** | 0.7597 | 0.7608 | 0.8808 | 0.8554 | Chronos-3 tiny |
| igbt_aging | 223 | **0.7097** | 0.7437 | 0.8552 | 0.7588 | 0.7801 | 1.0998 | 1.5280 | Basin-Tiny |
| lap_joint_cracks | 236 | **0.4898** | 0.5204 | 0.5165 | 0.5862 | 0.6273 | 2.1575 | 1.0052 | Basin-Tiny |
| milling | 400 | 0.4527 | 0.4747 | **0.4385** | 0.4509 | 0.4591 | 0.8248 | 0.8410 | Chronos-3 tiny |
| mosfet_aging | 400 | 0.9580 | 0.9334 | **0.9313** | 0.9721 | 0.9523 | 0.9757 | 1.7719 | Chronos-3 tiny |
| satellite_power | 126 | 1.0152 | 0.9948 | 1.0287 | **0.9712** | 0.9858 | 0.9990 | 1.0467 | TSFM-1-28M |
| turbofan | 400 | 0.8075 | 0.8195 | **0.8074** | 0.8149 | 0.8259 | 0.8556 | 0.8820 | Chronos-3 tiny |
| turbofan_flights | 400 | 0.7346 | **0.7298** | 0.7416 | 0.7460 | 0.7669 | 0.7587 | 0.9218 | Timestral-28M |
| **Overall (geometric mean)** | **4,985** | **0.7449** | 0.7600 | 0.7638 | 0.7747 | 0.7786 | 1.0294 | 1.0515 | **Basin-Tiny** |

**nCRPS:**

| Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8429** | 0.8721 | 0.8810 | 0.8952 | 0.8902 | 1.0673 | 1.0191 | Basin-Tiny |
| battery_hirf | 400 | 0.7696 | 0.7627 | **0.7091** | 0.7690 | 0.7592 | 0.8908 | 0.9933 | Chronos-3 tiny |
| battery_random_walk | 400 | 0.9517 | **0.9512** | 0.9556 | 0.9587 | 0.9542 | 0.9830 | 0.9893 | Timestral-28M |
| bearings_ims | 400 | 0.5446 | 0.5389 | 0.5401 | 0.5400 | **0.5377** | 0.8150 | 0.7545 | Simons-25M |
| capacitor_stress | 400 | **0.7484** | 0.8979 | 0.8147 | 0.9261 | 0.8677 | 0.9359 | 1.1818 | Basin-Tiny |
| composites | 400 | **0.4582** | 0.4727 | 0.5018 | 0.5310 | 0.4995 | 1.9171 | 1.1224 | Basin-Tiny |
| femto_bearing | 400 | 0.6525 | 0.6545 | **0.6419** | 0.6483 | 0.6482 | 0.8873 | 0.8800 | Chronos-3 tiny |
| igbt_aging | 223 | 0.7109 | **0.6770** | 0.7869 | 0.7180 | 0.7267 | 1.3436 | 1.5344 | Timestral-28M |
| lap_joint_cracks | 236 | **0.3957** | 0.4263 | 0.4054 | 0.5450 | 0.5286 | 1.9192 | 1.0144 | Basin-Tiny |
| milling | 400 | 0.3832 | 0.3976 | **0.3764** | 0.3827 | 0.3809 | 0.7624 | 0.8503 | Chronos-3 tiny |
| mosfet_aging | 400 | 0.9902 | 0.8977 | 0.9133 | 0.8986 | **0.8894** | 1.4968 | 1.6974 | Simons-25M |
| satellite_power | 126 | 1.0248 | 0.9904 | 1.0212 | **0.9602** | 0.9867 | 1.1612 | 1.0442 | TSFM-1-28M |
| turbofan | 400 | 0.6477 | 0.6404 | **0.6286** | 0.6383 | 0.6484 | 0.6754 | 0.7132 | Chronos-3 tiny |
| turbofan_flights | 400 | 0.6502 | **0.6333** | 0.6433 | 0.6578 | 0.6613 | 0.6972 | 0.8374 | Timestral-28M |
| **Overall (geometric mean)** | **4,985** | **0.6672** | 0.6731 | 0.6720 | 0.6953 | 0.6884 | 1.0489 | 1.0152 | **Basin-Tiny** |

Where Basin-Tiny leads, it leads by a wide margin: capacitor_stress (11% below Timestral-28M), igbt_aging (5%),
lap_joint_cracks (6%), composites (4%) and battery_aging (2.5%). Where it trails, the gaps are mostly small:
turbofan is a tie to the third decimal, and bearings_ims, femto_bearing and turbofan_flights are within 2%. The
clearest weaknesses are battery_hirf (a drone battery in flight) and mosfet_aging (power transistors switching), where the target jumps at the same instants as its covariates, and
milling and satellite_power. On the probabilistic score (nCRPS) the quantile bands of mosfet_aging are Basin-Tiny's
weakest result (0.990 against 0.889 for Simons-25M and 0.898 for Timestral-28M).

Of the further models, TSFM-1-28M is best on satellite_power (nMASE and nCRPS), Holt-Winters on battery_hirf
(nMASE, ahead of every pretrained model), and Simons-25M on bearings_ims and mosfet_aging (nCRPS). Holt-Winters'
worst results are on composites and lap_joint_cracks (nMASE 1.98 and 2.16, about twice the naive error).

### Median time of one forecast

> Measured on 2026-12-18. All models were timed again on 2026-12-28 by one script, on a CPU, with plain PyTorch on the GPU and with custom kernels; the Basin numbers changed little (Basin-Tiny 19.9 ms plain, 1.4 ms with kernels, 72 ms on a CPU): see [LATENCY_COMPARISON.md](LATENCY_COMPARISON.md).

| Model | Runs on | Precision | Median time of one forecast |
|---|---|---|---:|
| Basin-Tiny (plain PyTorch) | GPU | bf16 | 22.5 ms |
| Timestral-28M | GPU | float32 | 35.6 ms |
| Chronos-3 tiny | GPU | float32 | 36.4 ms |
| TSFM-1-28M | GPU | float32 | 59.3 ms |
| **Simons-25M** | GPU | float32 | **15.2 ms** |
| Holt-Winters | CPU, one process | float64 | 20.1 ms |
| AutoTheta | CPU, one process | float64 | 16.4 ms |

Measured on 2026-12-18 over the same 4,985 cases: one case per call, batch size 1, GPU synchronised before and after
each call, covariates given to the models that use them, an NVIDIA RTX 5070, torch 2.12. Every model runs as its
package ships it; no custom kernels in any row. Basin-Tiny is the plain-PyTorch version (`basin_tiny_pytorch.py`),
37% faster than Timestral-28M and Chronos-3 tiny; Simons-25M is the fastest of the seven (32% faster than Basin-Tiny),
TSFM-1-28M the slowest.

How the time depends on the history:

- Basin-Tiny: histories of 128 points or fewer need three model calls and take about 63 ms, longer ones about
  21.5 ms.
- The published models take about the same time at every length: Timestral-28M and Chronos-3 tiny 34–37 ms,
  TSFM-1-28M 59–60 ms, Simons-25M 15.0–15.3 ms.
- The classical models grow with the history: Holt-Winters from 6 ms (64 points) to 39 ms (2,048 points), AutoTheta
  from 8 ms to 247 ms. Their medians are low because 53% of the cases have 256 points of history or fewer; at 1,024
  points and more AutoTheta takes the longest of all seven (95th percentile 314 ms, Holt-Winters 140 ms).

#### With custom kernels: Basin-Tiny against Chronos-3 tiny

Two of the models ship custom GPU kernels. Basin-Tiny as released (`basin_tiny.load_model`) runs Triton kernels
replayed from CUDA graphs whenever the machine allows it; Chronos-3 tiny has a Triton kernel that switches itself on
from torch 2.14. Both were timed on the same 4,985 cases, in the same way, under torch 2.14.1 (Triton 3.8):

| Model | Custom kernels | Median time of one forecast | 5th–95th percentile | nMASE |
|---|---|---:|---:|---:|
| **Basin-Tiny** | Triton kernels in CUDA graphs | **1.39 ms** | 0.93–2.19 ms | **0.7448** |
| Chronos-3 tiny | Triton kernel (on from torch 2.14) | 25.2 ms | 24.0–27.0 ms | 0.7638 |

- Chronos-3's kernel makes it 31% faster (36.4 → 25.2 ms); Basin-Tiny's kernels make it about 16 times faster
  (22.5 → 1.39 ms). With custom kernels on both sides, Basin-Tiny is about 18 times faster than Chronos-3 tiny.
- Basin-Tiny gives the same forecasts with and without its kernels, bit for bit (checked on all 4,985 NASA and
  3,058 validation cases under torch 2.12 and 2.14). Chronos-3's scores barely move with its kernel (nMASE 0.7638
  either way).
- Under torch 2.12, the version Basin-Tiny's kernels were developed on, its median is 1.30 ms. Basin-Tiny takes about
  2 ms on histories of 128 points or fewer (three model calls) and 0.9–1.3 ms on longer ones up to 1,024 points; Chronos-3
  takes 25.0–25.3 ms at every length.
- Not tried: Chronos-3's optional `pipeline.compile()` (`torch.compile`), which is not its default.

How Basin-Tiny's kernels work and were verified: [BASIN_TINY_FULL_LATENCY.md](BASIN_TINY_FULL_LATENCY.md).

---

## 2. Operational sensor benchmark (16 datasets, 4,330 cases)

A second strictly held-out test, to support the NASA result. NASA remains our primary benchmark. With fourteen
datasets and 4,985 cases, though, it is a modest sample, so we wanted to check that the result also holds on more
data, from other laboratories and companies. Ideally that check would use an existing, coherent collection of
operational datasets, as NASA's is, but we found none. So we assembled one ourselves. That makes this benchmark a
weaker test than NASA: how the datasets were chosen cannot be checked from the outside, and the reader has to take
our word for it. How it is built: [src/17_operational_benchmark/README.md](../../src/17_operational_benchmark/README.md);
a longer report: [OPERATIONAL_BENCHMARK.md](OPERATIONAL_BENCHMARK.md).

**How the datasets were chosen.** We made one final search on 2026-12-17, after Basin-Tiny had finished training
and had been scored on NASA. It looked for public datasets of sensor measurements of cyber-physical machines. We took
what we found without first looking at how any model does on it. The only datasets left out were those outside that
domain, those that could not be downloaded, and those not licensed CC BY 4.0 or CC0. NASA data and anything used in
Basin's training or validation were excluded. The run settings were written down before the first forecast
(`results/model/operational_benchmark/PLAN.md`). The benchmark was then run once on all sixteen datasets, and the
results below are reported as they came out.

The sixteen datasets fall into three groups:

- **Machining (5):** a milling spindle, CNC turning, reaming, a bearing ring grinder, an end mill in titanium.
- **Motors, pumps, turbines and drives (7):** a micro gas turbine, centrifugal pumps, Kaplan turbines, a motor
  test bench, a planetary gearbox, an induction motor with a breaking rotor bar, an aircraft actuator.
- **Batteries and buildings (4):** an e-bike battery pack, second-life battery storage, home storage systems, an
  office building.

Cases are drawn and scored by the NASA benchmark's own code, unchanged and with the same settings. Every model is
run exactly as in section 1, with the same covariate handling.

### Overall

**nMASE** (median forecast):

| Model | Parameters | nMASE | Machining (5) | Motors, pumps, turbines, drives (7) | Batteries, buildings (4) | Datasets won (nMASE) |
|---|---:|---:|---:|---:|---:|---:|
| **Basin-Tiny** | 29.6M | **0.5573** | **0.6633** | **0.4555** | 0.6378 | 4 of 16 |
| Timestral-28M | 28M | 0.5757 | 0.6857 | 0.4844 | **0.6257** | **6 of 16** |
| TSFM-1-28M | 26.9M | 0.5767 | 0.7006 | 0.4629 | 0.6645 | 3 of 16 |
| Chronos-3 tiny | 25M | 0.5860 | 0.7158 | 0.4830 | 0.6400 | 1 of 16 |
| Simons-25M | 25.1M | 0.5921 | 0.6896 | 0.4963 | 0.6665 | 2 of 16 |
| AutoTheta | – | 0.8818 | 0.9002 | 0.8705 | 0.8790 | 0 of 16 |
| Holt-Winters | – | 0.9187 | 1.0228 | 0.9332 | 0.7817 | 0 of 16 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | nCRPS |
|---|---:|---:|
| **Basin-Tiny** | 29.6M | **0.4803** |
| Timestral-28M | 28M | 0.4927 |
| TSFM-1-28M | 26.9M | 0.4954 |
| Simons-25M | 25.1M | 0.5079 |
| Chronos-3 tiny | 25M | 0.5084 |
| Holt-Winters | – | 0.8462 |
| AutoTheta | – | 0.8953 |

Basin-Tiny has the best overall nMASE and nCRPS of the seven models. Its nMASE is 3.2% lower than Timestral-28M's,
3.4% lower than TSFM-1-28M's, 4.9% lower than Chronos-3 tiny's and 5.9% lower than Simons-25M's; its nCRPS is 2.5%,
3.0%, 5.5% and 5.4% lower. It leads on machining and on motors, pumps, turbines and drives. Timestral-28M leads on
batteries and buildings, where Basin-Tiny is second (nMASE 1.9% behind). Both classical models beat the naive
forecast here, but are far behind every pretrained model.

**In line with NASA.** The two held-out benchmarks were built from entirely different data and agree:

| Benchmark | Basin-Tiny nMASE | Next best nMASE | Lead | Basin-Tiny nCRPS | Next best nCRPS | Lead |
|---|---:|---|---:|---:|---|---:|
| NASA prognostics (14 datasets) | 0.7449 | Timestral-28M 0.7600 | 2.0% | 0.6672 | Chronos-3 tiny 0.6720 | 0.7% |
| Operational sensors (16 datasets) | 0.5573 | Timestral-28M 0.5757 | 3.2% | 0.4803 | Timestral-28M 0.4927 | 2.5% |

On both benchmarks, Basin-Tiny is first on nMASE and on nCRPS, the four published models follow within a few
percent, and the classical models are far behind.

**What a 3.2% lower nMASE means.** nMASE compares a model with the naive forecast. It does not say how low the error
could possibly go. Part of every sensor's movement is noise that no model can forecast, so on these datasets the best
achievable nMASE lies somewhere above zero, perhaps well above it. The closer the models get to that floor, the more a
few percent mean. Suppose, for illustration, that the floor were 0.50: Basin-Tiny would then be 0.057 above it and
Timestral-28M 0.076, so Basin-Tiny would have a quarter less avoidable error. We do not know for these datasets where
the floor of irreducible error is.

### Per dataset

**nMASE:**

| Group | Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | **0.9855** | 1.0070 | 1.0779 | 1.0642 | 1.0242 | 1.0221 | 1.1495 | Basin-Tiny |
| Machining | emco_turning | 40 | 0.7593 | **0.7532** | 0.7604 | 0.7884 | 0.7648 | 0.8449 | 0.9141 | Timestral-28M |
| Machining | reamed_bores | 400 | **0.4872** | 0.4946 | 0.5197 | 0.4949 | 0.5150 | 0.9231 | 0.7578 | Basin-Tiny |
| Machining | skf_grinder | 400 | **0.4998** | 0.5631 | 0.6358 | 0.5649 | 0.5346 | 1.2228 | 0.7913 | Basin-Tiny |
| Machining | qit_ti_milling | 400 | 0.7049 | 0.7180 | **0.6940** | 0.7195 | 0.7229 | 1.1482 | 0.9379 | Chronos-3 tiny |
| Motors | kit_gas_turbine | 82 | 0.4314 | 0.4024 | 0.4399 | 0.4476 | **0.4010** | 0.6339 | 0.9265 | Simons-25M |
| Motors | cira_pumps | 62 | 0.7929 | 0.8283 | 0.7720 | **0.7679** | 0.8307 | 0.8499 | 0.8993 | TSFM-1-28M |
| Motors | kaplan_hydro | 67 | 0.9715 | 1.0042 | 0.9822 | **0.9646** | 1.0002 | 1.0174 | 1.0700 | TSFM-1-28M |
| Motors | kassel_motor_bench | 365 | 0.9748 | **0.9745** | 0.9748 | 0.9775 | 0.9820 | 1.0053 | 1.0083 | Timestral-28M |
| Motors | planetary_gearbox | 361 | 0.6504 | 0.6494 | 0.6618 | 0.6625 | **0.6474** | 0.8946 | 0.8973 | Simons-25M |
| Motors | rotor_bar_fatigue | 400 | **0.0370** | 0.0595 | 0.0569 | 0.0435 | 0.0690 | 0.9092 | 0.4676 | Basin-Tiny |
| Motors | reprise_actuator | 400 | 0.5217 | 0.4962 | 0.5014 | **0.4875** | 0.5077 | 1.3754 | 1.0046 | TSFM-1-28M |
| Batteries, buildings | ebike_pack | 97 | 0.3787 | **0.3724** | 0.3826 | 0.3959 | 0.4188 | 0.5968 | 0.6262 | Timestral-28M |
| Batteries, buildings | rise_second_life | 400 | 0.8632 | **0.8596** | 0.8936 | 0.9317 | 0.9478 | 1.0460 | 1.0196 | Timestral-28M |
| Batteries, buildings | rwth_home_storage | 400 | 0.6649 | **0.6470** | 0.6572 | 0.6765 | 0.6692 | 0.7216 | 0.9886 | Timestral-28M |
| Batteries, buildings | lbnl_building59 | 400 | 0.7615 | **0.7401** | 0.7466 | 0.7816 | 0.7431 | 0.8288 | 0.9458 | Timestral-28M |
| | **Overall (geometric mean)** | **4,330** | **0.5573** | 0.5757 | 0.5860 | 0.5767 | 0.5921 | 0.9187 | 0.8818 | **Basin-Tiny** |

**nCRPS:**

| Group | Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | 0.9495 | **0.9362** | 0.9946 | 0.9910 | 0.9421 | 1.0976 | 1.1083 | Timestral-28M |
| Machining | emco_turning | 40 | 0.6928 | **0.6672** | 0.6758 | 0.6972 | 0.6828 | 0.9875 | 1.1685 | Timestral-28M |
| Machining | reamed_bores | 400 | 0.4133 | **0.4052** | 0.4275 | 0.4091 | 0.4224 | 0.8466 | 1.0706 | Timestral-28M |
| Machining | skf_grinder | 400 | **0.4120** | 0.4446 | 0.5060 | 0.4642 | 0.4366 | 1.0238 | 0.7316 | Basin-Tiny |
| Machining | qit_ti_milling | 400 | 0.5825 | 0.5809 | **0.5623** | 0.5928 | 0.5709 | 1.0538 | 0.9494 | Chronos-3 tiny |
| Motors | kit_gas_turbine | 82 | 0.3472 | **0.3209** | 0.3448 | 0.3420 | 0.3238 | 0.5315 | 0.7402 | Timestral-28M |
| Motors | cira_pumps | 62 | 0.6753 | 0.7000 | 0.6913 | **0.6506** | 0.6857 | 0.7247 | 0.7593 | TSFM-1-28M |
| Motors | kaplan_hydro | 67 | 0.9089 | 0.9088 | **0.8890** | 0.8910 | 0.9012 | 1.0826 | 1.0723 | Chronos-3 tiny |
| Motors | kassel_motor_bench | 365 | 0.9518 | **0.9505** | 0.9519 | 0.9549 | 0.9563 | 0.9980 | 0.9800 | Timestral-28M |
| Motors | planetary_gearbox | 361 | **0.5227** | 0.5251 | 0.5358 | 0.5349 | 0.5247 | 0.8182 | 0.7985 | Basin-Tiny |
| Motors | rotor_bar_fatigue | 400 | **0.0299** | 0.0530 | 0.0521 | 0.0379 | 0.0682 | 0.7336 | 0.9872 | Basin-Tiny |
| Motors | reprise_actuator | 400 | 0.4407 | 0.4304 | **0.4281** | 0.4307 | 0.4308 | 1.2436 | 0.9404 | Chronos-3 tiny |
| Batteries, buildings | ebike_pack | 97 | 0.3218 | **0.3011** | 0.3589 | 0.3150 | 0.3424 | 0.5000 | 0.5457 | Timestral-28M |
| Batteries, buildings | rise_second_life | 400 | **0.7889** | 0.8022 | 0.8110 | 0.8673 | 0.8471 | 0.9596 | 0.9609 | Basin-Tiny |
| Batteries, buildings | rwth_home_storage | 400 | 0.5623 | **0.5457** | 0.5547 | 0.5811 | 0.5640 | 0.6661 | 0.9237 | Timestral-28M |
| Batteries, buildings | lbnl_building59 | 400 | 0.6167 | 0.6014 | 0.6260 | 0.6453 | **0.5995** | 0.7034 | 0.8349 | Simons-25M |
| | **Overall (geometric mean)** | **4,330** | **0.4803** | 0.4927 | 0.5084 | 0.4954 | 0.5079 | 0.8462 | 0.8953 | **Basin-Tiny** |

Where Basin-Tiny leads: skf_grinder (6.5% below Simons-25M and 11% below Timestral-28M, and best on nCRPS as well),
rotor_bar_fatigue (15% below TSFM-1-28M), sanji_spindle (2.1%) and reamed_bores (1.5%).

Where it trails: on the four battery and building datasets, Timestral-28M has the best median forecast and Basin-Tiny
is 0.4% to 2.9% behind it. It is also 7% behind TSFM-1-28M on reprise_actuator, and 7–8% behind Simons-25M and
Timestral-28M on kit_gas_turbine. On kassel_motor_bench, kaplan_hydro and sanji_spindle, every model stays close to
the naive forecast (0.96 to 1.08).

### Median time of one forecast

| Model | Runs on | Precision | Median time of one forecast |
|---|---|---|---:|
| Basin-Tiny (plain PyTorch) | GPU | bf16 | 20.4 ms |
| Timestral-28M | GPU | float32 | 31.7 ms |
| Chronos-3 tiny | GPU | float32 | 31.9 ms |
| TSFM-1-28M | GPU | float32 | 54.2 ms |
| **Simons-25M** | GPU | float32 | **13.8 ms** |
| Holt-Winters | CPU, one process | float64 | 33.3 ms |
| AutoTheta | CPU, one process | float64 | 20.7 ms |

The same machine and method as in section 1 (RTX 5070, torch 2.12, one case per call, batch size 1). The timings
are in line with NASA. Basin-Tiny's plain-PyTorch version is again 36% faster than Timestral-28M and Chronos-3 tiny
(37% on NASA). Simons-25M is again the fastest model, and TSFM-1-28M the slowest. The released Basin-Tiny with its
custom kernels was not timed on this benchmark; on NASA it takes 1.39 ms.

---

## 3. Validation set (15 sources, 3,991 cases)

Fifteen public, permissively licensed recordings (CC BY 4.0) that Basin-Tiny never trained on (`val_add_v5`). Cases are
drawn the same way as NASA cases: history lengths from 64 to 2,048 points, a 112-point forecast, up to five covariates,
history only.

The fifteen sources fall into two groups that play different roles.

**Group A — cyber-physical sensor measurements (8 sources).** These are the measurements Basin is meant for:
machines and components under load, wear and degradation, recorded by their own sensors.

| Source | What it is |
|---|---|
| `icnc_milling` | CNC milling: spindle vibration and chatter |
| `machine_tool_heating` | A large machine tool warming up: temperatures and thermal drift |
| `orc_turbogenerator` | 300 kW ORC turbogenerator: shaft vibration and plant process data through run-ups and run-downs |
| `redox_flow` | 59 zero-gap redox flow cells under cycling |
| `screw_driving` | Industrial screw driving: torque and angle per operation |
| `steel_fatigue_dfos` | Steel beams in fatigue: fibre-optic strain |
| `supercap_discharge` | Discharge curves of 25 F and 50 F supercapacitors of six makers |
| `xjtu_sy_bearing` | XJTU-SY bearings run to failure: two accelerometers |

**Group B — targeted stress patterns (7 sources).** These were chosen for particular signal patterns on which
earlier Basin models made characteristic mistakes. They were used to find and fix those weaknesses, not because
they represent the bulk of the data Basin is for. Their common trait: a rough, fast-moving target whose jumps
coincide, at the same instant, with jumps in a covariate (switching power electronics, battery current and voltage
under a drone's changing load, or aircraft flight faults).

| Source | What it is |
|---|---|
| `kios_m300` | DJI M300 drone flights (KIOS, University of Cyprus): battery voltage and current, motion, wind |
| `kios_m300_vo` | The same drone with visual odometry: plus the speed and voltage of the four motors |
| `cmu_vtol` | Package-delivery VTOL drone (Carnegie Mellon University): battery, wind, position |
| `cmu_m100` | Package-delivery quadcopter, DJI M100 (Carnegie Mellon University) |
| `surge_transistors` | Surge-current tests of modern power transistors: DC, AC and switching captures |
| `gan_dpt_s50` | GaN transistor double-pulse captures: gate and drain voltage, currents |
| `alfa` | ALFA fixed-wing UAV fault flights (Carnegie Mellon University): 44 flights with engine or control-surface failures |

The sensor data we care most about — bearings, milling, machine tools, batteries and cells under slow
degradation, structures in fatigue — overwhelmingly looks like Group A. So do the real-world sources Basin was
trained on. On Group A, Basin-Tiny beats all four published models clearly; that is the result that matters most for
Basin's purpose. Group B is the deliberately hard part, where Basin-Tiny is now level with the published models.

### Overall

| Model | nMASE, all 15 | nCRPS, all 15 | nMASE, Group A (8) | nCRPS, Group A (8) | nMASE, Group B (7) | nCRPS, Group B (7) | Sources won (nMASE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Basin-Tiny** | **0.5558** | **0.5014** | **0.3688** | **0.3310** | 0.8884 | 0.8058 | **5 of 15 (4 of 8 in A, 1 of 7 in B)** |
| Simons-25M | 0.5880 | 0.5099 | 0.4053 | 0.3400 | 0.8996 | 0.8103 | 3 of 15 (2 of 8 in A, 1 of 7 in B) |
| Timestral-28M | 0.5943 | 0.5125 | 0.4221 | 0.3506 | **0.8786** | **0.7910** | **5 of 15 (2 of 8 in A, 3 of 7 in B)** |
| TSFM-1-28M | 0.6073 | 0.5359 | 0.4339 | 0.3719 | 0.8919 | 0.8136 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| Chronos-3 tiny | 0.6291 | 0.5638 | 0.4641 | 0.4170 | 0.8907 | 0.7961 | 2 of 15 (0 of 8 in A, 2 of 7 in B) |
| Holt-Winters | 0.7973 | 0.7243 | 0.6201 | 0.5296 | 1.0625 | 1.0359 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| AutoTheta | 0.9123 | 0.8452 | 0.7800 | 0.7111 | 1.0912 | 1.0298 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |

- **All 15 sources:** Basin-Tiny's nMASE is 5.5% lower than Simons-25M's, 6.5% lower than Timestral-28M's, 8.5%
  lower than TSFM-1-28M's and 11.7% lower than Chronos-3 tiny's; its nCRPS 1.7%, 2.2%, 6.4% and 11.1% lower.
- **Group A:** nMASE 9.0% lower than Simons-25M, 12.6% lower than Timestral-28M, 15.0% lower than TSFM-1-28M and
  20.5% lower than Chronos-3 tiny; nCRPS 2.6%, 5.6%, 11.0% and 20.6% lower. Basin-Tiny is the best model on 4 of
  the 8 sources, Simons-25M and Timestral-28M on 2 each.
- **Group B:** the five pretrained models lie within 2.4% of each other on nMASE (0.879 to 0.900). Basin-Tiny is
  1.1% behind Timestral-28M and ahead of the other three; on nCRPS it is behind Timestral-28M and Chronos-3 tiny and
  ahead of Simons-25M and TSFM-1-28M.
- **Classical models:** Holt-Winters and AutoTheta beat the naive forecast on Group A, where many signals are smooth
  and slowly changing, but not on Group B. They are far behind every pretrained model on both groups and are best
  on no source.
- All models were run exactly as on NASA (same packages, versions and covariate handling, section 1); the 14 original
  sources come from `val_add_v4` (unchanged) and `alfa` (933 cases) was added on 2026-12-22 (`val_add_v5`,
  [VALIDATION_LEADERBOARD_WITH_ALFA.md](VALIDATION_LEADERBOARD_WITH_ALFA.md)).
- During development, checkpoints were selected on a weighted version of this score in which each Group B source
  counted double (on `val_add_v5`: Basin-Tiny 0.6453, Timestral-28M 0.6730, Chronos-3 tiny 0.7027; on `val_add_v4`:
  0.6244, 0.6551, 0.6868). The tables here weigh every source equally, as on NASA.

### Per source

**nMASE:**

| Group | Source | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | **0.4632** | 0.5397 | 0.5548 | 0.6017 | 0.5436 | 0.8468 | 0.9393 | Basin-Tiny |
| A | machine_tool_heating | 105 | **0.6040** | 0.6456 | 0.6419 | 0.6603 | 0.6480 | 0.7300 | 0.8015 | Basin-Tiny |
| A | orc_turbogenerator | 49 | 0.7853 | **0.7470** | 0.7698 | 0.7681 | 0.7664 | 0.8011 | 0.9409 | Timestral-28M |
| A | redox_flow | 300 | **0.5039** | 0.9666 | 0.7644 | 0.9079 | 0.7389 | 0.8938 | 0.8482 | Basin-Tiny |
| A | screw_driving | 300 | 0.2961 | **0.2827** | 0.3308 | 0.3137 | 0.2901 | 0.3733 | 0.5263 | Timestral-28M |
| A | steel_fatigue_dfos | 33 | 0.4543 | 0.5199 | 0.5683 | 0.4759 | **0.4467** | 0.6451 | 0.7713 | Simons-25M |
| A | supercap_discharge | 284 | **0.0310** | 0.0363 | 0.0732 | 0.0404 | 0.0380 | 0.1914 | 0.6100 | Basin-Tiny |
| A | xjtu_sy_bearing | 275 | 0.7417 | 0.7508 | 0.7468 | 0.7512 | **0.7408** | 1.0718 | 0.9212 | Simons-25M |
| B | alfa | 933 | 0.8963 | **0.8808** | 0.8845 | 0.9172 | 0.9023 | 1.1695 | 1.1245 | Timestral-28M |
| B | cmu_m100 | 265 | 1.0049 | **0.9606** | 0.9826 | 0.9932 | 0.9869 | 1.0806 | 1.2006 | Timestral-28M |
| B | cmu_vtol | 184 | 0.8023 | 0.7878 | **0.7686** | 0.7848 | 0.7852 | 0.9088 | 1.0673 | Chronos-3 tiny |
| B | gan_dpt_s50 | 300 | 0.8667 | **0.8575** | 0.9279 | 0.8724 | 0.9391 | 1.4104 | 1.0359 | Timestral-28M |
| B | kios_m300 | 232 | 0.9829 | 0.9783 | **0.9772** | 0.9847 | 0.9834 | 1.0162 | 1.0091 | Chronos-3 tiny |
| B | kios_m300_vo | 131 | 0.8698 | 0.8815 | 0.8724 | 0.8849 | **0.8407** | 0.9322 | 1.1473 | Simons-25M |
| B | surge_transistors | 300 | **0.8156** | 0.8200 | 0.8419 | 0.8262 | 0.8781 | 0.9963 | 1.0656 | Basin-Tiny |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.5558** | 0.5943 | 0.6291 | 0.6073 | 0.5880 | 0.7973 | 0.9123 | **Basin-Tiny** |

**nCRPS:**

| Group | Source | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | **0.3711** | 0.4179 | 0.4587 | 0.4958 | 0.4297 | 0.6702 | 0.8458 | Basin-Tiny |
| A | machine_tool_heating | 105 | **0.5014** | 0.5251 | 0.5644 | 0.5483 | 0.5256 | 0.6190 | 0.7002 | Basin-Tiny |
| A | orc_turbogenerator | 49 | 0.7054 | **0.6470** | 0.6899 | 0.6807 | 0.6523 | 0.6721 | 0.8576 | Timestral-28M |
| A | redox_flow | 300 | **0.3894** | 0.7394 | 0.6298 | 0.7672 | 0.5805 | 0.7211 | 0.7224 | Basin-Tiny |
| A | screw_driving | 300 | 0.2748 | **0.2611** | 0.2914 | 0.2779 | 0.2681 | 0.3210 | 0.4849 | Timestral-28M |
| A | steel_fatigue_dfos | 33 | 0.4026 | 0.4294 | 0.4461 | 0.4044 | **0.3808** | 0.5498 | 0.6414 | Simons-25M |
| A | supercap_discharge | 284 | 0.0413 | **0.0313** | 0.1011 | 0.0366 | 0.0331 | 0.1637 | 0.6121 | Timestral-28M |
| A | xjtu_sy_bearing | 275 | **0.6167** | 0.6202 | 0.6181 | 0.6268 | 0.6181 | 1.0646 | 0.9359 | Basin-Tiny |
| B | alfa | 933 | 0.7521 | **0.7388** | 0.7450 | 0.7842 | 0.7625 | 0.9762 | 1.0168 | Timestral-28M |
| B | cmu_m100 | 265 | 0.8704 | **0.8466** | 0.8769 | 0.8819 | 0.8747 | 1.0810 | 1.1115 | Timestral-28M |
| B | cmu_vtol | 184 | 0.6654 | 0.6501 | **0.6357** | 0.6529 | 0.6495 | 0.8534 | 0.9605 | Chronos-3 tiny |
| B | gan_dpt_s50 | 300 | 0.8692 | **0.8455** | 0.8937 | 0.8528 | 0.9036 | 1.5160 | 1.0123 | Timestral-28M |
| B | kios_m300 | 232 | 0.9656 | 0.9631 | **0.9627** | 0.9723 | 0.9663 | 1.0102 | 1.0078 | Chronos-3 tiny |
| B | kios_m300_vo | 131 | 0.7542 | 0.7383 | **0.7126** | 0.7867 | 0.7233 | 0.9169 | 1.0506 | Chronos-3 tiny |
| B | surge_transistors | 300 | 0.7999 | **0.7926** | 0.7958 | 0.8012 | 0.8388 | 1.0123 | 1.0559 | Timestral-28M |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.5014** | 0.5125 | 0.5638 | 0.5359 | 0.5099 | 0.7243 | 0.8452 | **Basin-Tiny** |

Where Basin-Tiny leads on Group A, it leads the next-best model by a wide margin: redox_flow (32% below
Simons-25M), supercap_discharge (15% below Timestral-28M), icnc_milling (14% below Timestral-28M) and
machine_tool_heating (6% below Chronos-3 tiny). Simons-25M is best on steel_fatigue_dfos (Basin-Tiny 1.7% behind)
and xjtu_sy_bearing (0.1%); Timestral-28M on orc_turbogenerator and screw_driving. On the probabilistic score,
supercap_discharge is the one Group A source where Basin-Tiny's quantile bands are clearly worse (nCRPS 0.041
against 0.031 for Timestral-28M), although its median forecast is the best.

---

## 4. What this means

- On data of the kind Basin is built for (validation Group A), Basin-Tiny is clearly the best of the seven
  models: 9–21% lower median-forecast error than the four published `<= 30M` models and best on 4 of 8 sources.
- On the strictly held-out NASA benchmark, Basin-Tiny has the best overall nMASE and nCRPS of all seven models
  (the four published `<= 30M` models, Holt-Winters and AutoTheta) and wins the most datasets on nMASE (6 of 14;
  Chronos-3 tiny 5).
- The second strictly held-out benchmark supports this on more data. It holds sixteen operational datasets, gathered
  in one search after training and run once. Basin-Tiny is again first on both scores: its nMASE is 3.2% lower and
  its nCRPS 2.5% lower than those of the next model, Timestral-28M. Timestral-28M is the stronger model on batteries
  and buildings.
- On both held-out benchmarks, Basin-Tiny's lead over the published models is 2–6% on nMASE. On validation Group A
  it is 9–21%. A larger margin is to be expected on the set that steered development.
- On both held-out benchmarks, Basin-Tiny's plain-PyTorch version is about 36% faster than Timestral-28M and
  Chronos-3 tiny.
- The remaining weakness is the Group B pattern — rough targets that jump together with a covariate at the same
  instant. On validation Group B, Basin-Tiny is level with the published models. On NASA the pattern shows up as
  battery_hirf and mosfet_aging, where Basin-Tiny trails the best model by 3–4%.

## 5. Reproducing

| What | Where |
|---|---|
| Checkpoint | `results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt` (loader: `load_basin_next_checkpoint()` in `src/15_basin_tiny/eval_v4.py`, EMA weights) |
| Basin-Tiny NASA forecasts | `results/basin_next/bn_v13_v11a_safeq_head/nasa_v13_v11a_safeq_cov.npz` |
| Basin-Tiny scores (NASA and validation) | `results/basin_next/bn_v13_v11a_safeq_head/v13_final_audit.json` |
| Timestral-28M / Chronos-3 tiny forecasts | `results/basin_next/nasa_cache/`, `results/basin_next/val_add_v4_cache/` |
| Latency of the NASA run | `python src/15_basin_tiny/nasa_latency.py --models basin_pytorch chronos3_tiny timestral_28m`; per-case times in `results/basin_next/nasa_latency/full_*.npz` |
| TSFM-1-28M, Simons-25M, Holt-Winters, AutoTheta (forecasts, scores, latency) | `python src/15_basin_tiny/nasa_latency.py --tag new4 --models tsfm1_28m simons_25m holtwinters autotheta`; forecasts and per-case times in `results/basin_next/nasa_latency/new4_*.npz`, scores in `new4_summary.json` |
| With custom kernels (Basin-Tiny as released, Chronos-3 tiny) | a second WSL environment with torch 2.14.1 and chronos-forecasting 3.0.0: `python src/15_basin_tiny/nasa_latency.py --tag kernels214 --models basin_tiny chronos3_tiny`; under torch 2.12: `--tag kernels212 --models basin_tiny`; results in `results/basin_next/nasa_latency/kernels214_*`, `kernels212_*` |
| TSFM-1-28M, Simons-25M, Holt-Winters, AutoTheta on the validation set | `python src/15_basin_tiny/nasa_latency.py --tag val4 --cases data/05_benchmarks/val_add_v4 --models tsfm1_28m simons_25m holtwinters autotheta`; forecasts in `results/basin_next/nasa_latency/val4_*.npz`, scores in `val4_summary.json` |
| Operational sensor benchmark: readers, conversion, case drawing | `src/17_operational_benchmark/` (README there); raw downloads `data/05_benchmarks/OPS/<dataset>/`, tables and cases `data/05_benchmarks/OPS_processed/` |
| Operational sensor benchmark: settings fixed before the run | `results/model/operational_benchmark/PLAN.md` |
| Operational sensor benchmark: all seven models (forecasts, scores, latency) | in WSL with `HF_HUB_OFFLINE=1`: `python src/15_basin_tiny/nasa_latency.py --tag ops --cases data/05_benchmarks/OPS_processed --models basin_pytorch timestral_28m chronos3_tiny tsfm1_28m simons_25m holtwinters autotheta`; results in `results/basin_next/nasa_latency/ops_*.npz`, scores in `ops_summary.json` |
| Validation cases | `data/05_benchmarks/val_add_v5/cases.parquet` (15 sources incl. `alfa`, 3,991 cases; `sources.json`; legacy 14-source set in `data/05_benchmarks/val_add_v4/`) |
| NASA cases | `data/05_benchmarks/NASA_processed` |
| Scoring | `summarize_nasa()` in `src/15_basin_tiny/eval_nasa.py`; `score()` in `experiments/neon/eval_candidate.py`; audit run `experiments/neon/eval_v10_audit.py` |
| Cloud copy | Azure container `checkpoints`, folder `basin_tiny/` |

The NASA table was recomputed on 2026-12-17 from the stored forecasts of all three models. It reproduces the audit
file's figures (Basin-Tiny 0.7449 / 0.6672, Timestral-28M 0.7600 / 0.6731, Chronos-3 tiny 0.7638 / 0.6720).
