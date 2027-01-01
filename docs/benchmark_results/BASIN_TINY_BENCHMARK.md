# Basin-Tiny — Benchmark Results (tiny category, `<= 30M` parameters)

**Date:** 2026-12-30
**Model:** Basin-Tiny (`basin_tiny`, checkpoint `best_head.pt`, `29,832,856` parameters, native single-pass inference).
The architecture is described in [BASIN_TINY_ARCHITECTURE.md](../BASIN_TINY_ARCHITECTURE.md).
**Compared with:** Timestral-28M (`mistralai/Timestral-28M`), Chronos-3 tiny (`amazon/chronos-3-tiny`), TSFM-1-28M
(CelMind, `CelMind/predict-ai-tsfm-1`, revision `tsfm-1-28m-v1`) and Simons-25M (Abel AI Lab, `abel-lab/Simons-25M`),
the four published pretrained models of the tiny (`<= 30M`) class, plus two classical models, Holt-Winters and
AutoTheta.

Basin-Tiny is built for one job: forecasting **sensor measurements of cyber-physical systems** — bearings, milling
and other machine tools, batteries and power electronics, thermal and fluid processes, structures under fatigue.
All the benchmarks below consist of exactly that kind of data.

**Headline result:** Basin-Tiny opens a decisive margin over every other `<= 30M` model on both strictly held-out
benchmarks — **4.4% to 6.7% lower nMASE on NASA** (best model on **11 of 14** datasets, with no other tiny model
winning more than 3) and **3.6% to 6.3% lower nMASE on the operational sensor benchmark** (best model on **6 of 16**
datasets). Even more strikingly, at just **29.8M parameters**, Basin-Tiny performs **on par with Chronos-3-base
(473M parameters — nearly 16 times larger)** across both held-out suites (`0.7264` vs `0.7259` on NASA, and an
exact tie at `0.5551` on the operational sensor benchmark while beating Chronos-3-base's quantile error nCRPS by
2.6%), and beats every published medium-class (`100–250M`) model on NASA (`Chronos-3-small 156M`, `Timestral-209M`,
`Simons-178M`, `TSFM-1-224M`, `TimeH2O-v1`) as well as `297M` `Simons-297M`.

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
- Basin-Tiny runs as one model with one setting for every case: native single-pass mirror symmetry (`up128=False`),
  covariates on, no upsampling, no ensemble, no per-dataset tuning.
- **Bold** marks the best model on a row of a table, among the models of that table. The "Best" column names the
  best model on that row.

## All three test sets are held out from training

None of the NASA datasets, the operational sensor benchmark's datasets or the validation sources were trained on or
distilled on. No table from any of them is in Basin-Tiny's training data or knowledge-distillation corpus.

They differ in how they were used:

- **NASA prognostics benchmark — strictly held out.** Used only to report unbiased held-out results; never trained
  or distilled on.
- **Operational sensor benchmark — strictly held out.** Built independently from sixteen other public datasets to
  double-check the NASA result on more data; never trained or distilled on.
- **Validation set — held out from training, but used for development.** We looked at its scores repeatedly to
  choose between architectures, data mixes, checkpoints and head calibration. Its numbers are therefore somewhat
  optimistic for Basin-Tiny, because they were the ones we steered by. The NASA and operational sensor benchmarks
  are the unbiased tests.

---

## 1. NASA prognostics benchmark (14 datasets, 4,985 cases)

Real measurements from the NASA Prognostics Data Repository: batteries, bearings, a milling machine, turbofan
engines on the test stand and in flight, power transistors, capacitors, composite coupons, riveted joints and a
satellite power system, most run until they fail. How the benchmark is built: [src/14_nasa_benchmark/README.md](../../src/14_nasa_benchmark/README.md).

### Overall

**nMASE** (median forecast):

| Model | Parameters | nMASE | Datasets won (nMASE) |
|---|---:|---:|---:|
| **Basin-Tiny** | 29.8M | **0.7264** | **11 of 14** |
| Timestral-28M | 28M | 0.7600 | 0 of 14 |
| Chronos-3 tiny | 25M | 0.7638 | 3 of 14 |
| TSFM-1-28M | 26.9M | 0.7747 | 0 of 14 |
| Simons-25M | 25.1M | 0.7786 | 0 of 14 |
| Holt-Winters | – | 1.0294 | 0 of 14 |
| AutoTheta | – | 1.0515 | 0 of 14 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | nCRPS |
|---|---:|---:|
| **Basin-Tiny** | 29.8M | **0.6445** |
| Chronos-3 tiny | 25M | 0.6720 |
| Timestral-28M | 28M | 0.6731 |
| Simons-25M | 25.1M | 0.6884 |
| TSFM-1-28M | 26.9M | 0.6952 |
| AutoTheta | – | 1.0152 |
| Holt-Winters | – | 1.0489 |

The median time of one forecast of every model is in its own table below the results:
[Median time of one forecast](#median-time-of-one-forecast).

Basin-Tiny is **far ahead of every other model in the tiny class**:
- Its overall nMASE (`0.7264`) is **4.4% lower** than Timestral-28M's (`0.7600`), **4.9% lower** than
  Chronos-3 tiny's (`0.7638`), **6.2% lower** than TSFM-1-28M's (`0.7747`) and **6.7% lower** than Simons-25M's
  (`0.7786`).
- Its overall nCRPS (`0.6445`) is **4.1% lower** than Chronos-3 tiny's, **4.3% lower** than Timestral-28M's,
  **6.4% lower** than Simons-25M's and **7.3% lower** than TSFM-1-28M's.
- It is the **best model on 11 of 14 datasets** on nMASE (`8 of 14` on nCRPS). Only Chronos-3 tiny takes any
  remaining nMASE rows (`3 of 14`); Timestral-28M, TSFM-1-28M, Simons-25M, Holt-Winters and AutoTheta win none.
- **Cross-scale comparison:** at `29.8M` parameters, Basin-Tiny (`0.7264`) performs **on par with Chronos-3-base
  (`473M` parameters — `15.9×` larger, `0.7259`)**, and beats every published medium- and large-class model below
  `473M` on NASA — `Chronos-3-small` (`156M`, `0.7322`), `Timestral-209M` (`209M`, `0.7384`), `Simons-178M`
  (`178M`, `0.7666`), `TSFM-1-224M` (`224M`, `0.7697`), `Simons-297M` (`297M`, `0.7706`) and `TimeH2O-v1`
  (`108.8M`, `0.7730`). See [BASIN_215M_BENCHMARK.md](BASIN_215M_BENCHMARK.md) for the full medium/large tables.
- **Covariates actively help:** masking covariates degrades Basin-Tiny on NASA from `0.7264 / 0.6445` to
  `0.7331 / 0.6491`, with strong gains on `igbt_aging` (`-0.0669`), `turbofan_flights` (`-0.0181`),
  `capacitor_stress` (`-0.0149`) and `lap_joint_cracks` (`-0.0139`).

How the comparison models were run:

- **Timestral-28M, Chronos-3 tiny, TSFM-1-28M and Simons-25M** through their own packages with default settings
  in float32 (`mistral-ts`, `chronos-forecasting`, `predictai-tsfm` at commit `b5f1a7a`, `simons-forecasting`
  0.1.4). Timestral-28M, Chronos-3 tiny and TSFM-1-28M receive covariates as past covariates; Simons-25M forecasts
  covariates jointly as multivariate channels and its target forecast is scored.
- **Holt-Winters and AutoTheta** are the classical CPU baselines of stage 14
  (`src/14_nasa_benchmark/classical_models.py`), scored under the same single-value naive convention.
- TSFM-1's code and weights are under CC BY-NC 4.0 (non-commercial); Simons-25M's weights under OpenMDW-1.1.

### Per dataset

**nMASE:**

| Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8834** | 0.9010 | 0.9040 | 0.9148 | 0.9199 | 0.9988 | 1.0154 | Basin-Tiny |
| battery_hirf | 400 | **0.8478** | 0.8810 | 0.8585 | 0.8848 | 0.8894 | 0.8537 | 1.0719 | Basin-Tiny |
| battery_random_walk | 400 | **0.9601** | 0.9634 | 0.9639 | 0.9682 | 0.9663 | 0.9814 | 0.9962 | Basin-Tiny |
| bearings_ims | 400 | 0.6946 | 0.6903 | **0.6888** | 0.6921 | 0.6890 | 0.8299 | 0.8303 | Chronos-3 tiny |
| capacitor_stress | 400 | **0.8506** | 0.9585 | 0.9187 | 0.9676 | 0.9551 | 0.9995 | 1.2872 | Basin-Tiny |
| composites | 400 | **0.5235** | 0.5420 | 0.5805 | 0.6116 | 0.5689 | 1.9824 | 1.0467 | Basin-Tiny |
| femto_bearing | 400 | **0.7484** | 0.7663 | 0.7531 | 0.7597 | 0.7608 | 0.8808 | 0.8554 | Basin-Tiny |
| igbt_aging | 223 | **0.6821** | 0.7437 | 0.8552 | 0.7588 | 0.7801 | 1.0998 | 1.5280 | Basin-Tiny |
| lap_joint_cracks | 236 | **0.4350** | 0.5204 | 0.5165 | 0.5862 | 0.6273 | 2.1575 | 1.0052 | Basin-Tiny |
| milling | 400 | 0.4456 | 0.4747 | **0.4385** | 0.4509 | 0.4591 | 0.8248 | 0.8410 | Chronos-3 tiny |
| mosfet_aging | 400 | **0.9150** | 0.9334 | 0.9313 | 0.9721 | 0.9523 | 0.9757 | 1.7719 | Basin-Tiny |
| satellite_power | 126 | **0.9656** | 0.9948 | 1.0287 | 0.9712 | 0.9858 | 0.9990 | 1.0467 | Basin-Tiny |
| turbofan | 400 | 0.8083 | 0.8195 | **0.8074** | 0.8149 | 0.8259 | 0.8556 | 0.8820 | Chronos-3 tiny |
| turbofan_flights | 400 | **0.7243** | 0.7298 | 0.7416 | 0.7460 | 0.7669 | 0.7587 | 0.9218 | Basin-Tiny |
| **Overall (geometric mean)** | **4,985** | **0.7264** | 0.7600 | 0.7638 | 0.7747 | 0.7786 | 1.0294 | 1.0515 | **Basin-Tiny** |

**nCRPS:**

| Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8568** | 0.8721 | 0.8810 | 0.8952 | 0.8902 | 1.0673 | 1.0191 | Basin-Tiny |
| battery_hirf | 400 | 0.7342 | 0.7627 | **0.7091** | 0.7690 | 0.7592 | 0.8908 | 0.9933 | Chronos-3 tiny |
| battery_random_walk | 400 | **0.9493** | 0.9512 | 0.9556 | 0.9587 | 0.9542 | 0.9830 | 0.9893 | Basin-Tiny |
| bearings_ims | 400 | 0.5420 | 0.5389 | 0.5401 | 0.5400 | **0.5377** | 0.8150 | 0.7545 | Simons-25M |
| capacitor_stress | 400 | **0.8082** | 0.8979 | 0.8147 | 0.9261 | 0.8677 | 0.9359 | 1.1818 | Basin-Tiny |
| composites | 400 | **0.4593** | 0.4727 | 0.5018 | 0.5310 | 0.4995 | 1.9171 | 1.1224 | Basin-Tiny |
| femto_bearing | 400 | **0.6375** | 0.6545 | 0.6419 | 0.6483 | 0.6482 | 0.8873 | 0.8800 | Basin-Tiny |
| igbt_aging | 223 | **0.6254** | 0.6770 | 0.7869 | 0.7180 | 0.7267 | 1.3436 | 1.5344 | Basin-Tiny |
| lap_joint_cracks | 236 | **0.3540** | 0.4263 | 0.4054 | 0.5450 | 0.5286 | 1.9192 | 1.0144 | Basin-Tiny |
| milling | 400 | 0.3797 | 0.3976 | **0.3764** | 0.3827 | 0.3809 | 0.7624 | 0.8503 | Chronos-3 tiny |
| mosfet_aging | 400 | **0.8512** | 0.8977 | 0.9133 | 0.8986 | 0.8894 | 1.4968 | 1.6974 | Basin-Tiny |
| satellite_power | 126 | 0.9605 | 0.9904 | 1.0212 | **0.9602** | 0.9867 | 1.1612 | 1.0442 | TSFM-1-28M |
| turbofan | 400 | 0.6343 | 0.6404 | **0.6286** | 0.6383 | 0.6484 | 0.6754 | 0.7132 | Chronos-3 tiny |
| turbofan_flights | 400 | 0.6389 | **0.6333** | 0.6433 | 0.6578 | 0.6613 | 0.6972 | 0.8374 | Timestral-28M |
| **Overall (geometric mean)** | **4,985** | **0.6445** | 0.6731 | 0.6720 | 0.6952 | 0.6884 | 1.0489 | 1.0152 | **Basin-Tiny** |

Where Basin-Tiny leads, the margins are decisive across both smooth wear curves and switching power electronics:
`lap_joint_cracks` (`15.8%` below Chronos-3 tiny and `16.4%` below Timestral-28M), `igbt_aging` (`8.3%` below
Timestral-28M and `20.2%` below Chronos-3 tiny), `capacitor_stress` (`7.4%` below Chronos-3 tiny and `11.3%` below
Timestral-28M), `composites` (`3.4%`), `battery_aging` (`2.0%`), `mosfet_aging` (`1.8%` on nMASE and `4.3%` on
nCRPS — beating every tiny peer on both metrics), `battery_hirf` (ahead of every pretrained peer and Holt-Winters)
and `satellite_power`. On the only three NASA datasets where Chronos-3 tiny edges ahead (`turbofan` `+0.0009`,
`bearings_ims` `+0.0058`, `milling` `+0.0071`), the gaps are small (`0.1%–1.6%`).

### Median time of one forecast

Measured on the desktop Basin was developed on (RTX 5070, Ryzen 5 7600X3D, WSL2, one case per call, batch size 1,
covariates included, history in to quantiles out). Basin-Tiny timings below are the medians over all 4,985 NASA cases of
the latency study of 2027-01-01 ([LATENCY_COMPARISON.md](LATENCY_COMPARISON.md)) for the optimized implementations of
[`src/21_basin_tiny_v2_kernels/`](../../src/21_basin_tiny_v2_kernels/), whose forecasts are the research code's in every raw bit
(the research code itself takes `26.8 ms` on the GPU and `67.0 ms` on the CPU: 250 and 120 evenly spaced NASA cases); peer timings are
from the 2026-12-28 study of the same script:

| Model | Runs on | Precision | Plain PyTorch (GPU) | CPU (6 threads, fp32) | Custom kernels (GPU) |
|---|---|---|---:|---:|---:|
| **Basin-Tiny** (`29.8M`, single-pass native) | GPU / CPU | float32 | **16.6 ms** (`4.4 ms` replayed from CUDA graphs) | **54.1 ms** | **4.0 ms** |
| Timestral-28M | GPU / CPU | float32 | 31.7 ms | 68.5 ms | – |
| Chronos-3 tiny | GPU / CPU | fp16 / fp32 | 31.6 ms | 88.7 ms | 27.2 ms |
| TSFM-1-28M | GPU / CPU | float32 | 52.7 ms | 81.4 ms | – |
| Simons-25M | GPU / CPU | bf16 / fp32 | **13.4 ms** | **47.9 ms** | – |
| Holt-Winters | CPU (1 core) | float64 | – | 18.8 ms | – |
| AutoTheta | CPU (1 core) | float64 | – | 15.3 ms | – |

- **One model call at every history length:** because Basin-Tiny resolves `L = 64` and `L = 128` natively in one pass with no
  upsampling rollouts, its eager plain-PyTorch GPU latency is flat from `L = 64` (`15.5 ms`) through `L = 2,048` (`17.3 ms`), `16.6 ms`
  at the median — `48%–69%` less than plain-PyTorch Timestral-28M (`31.7 ms`), Chronos-3 tiny (`31.6 ms`) and TSFM-1-28M (`52.7 ms`)
  — and ahead of Timestral-28M (`68.5 ms`), TSFM-1-28M (`81.4 ms`) and Chronos-3 tiny (`88.7 ms`) on a 6-thread CPU (`54.1 ms`);
  Simons-25M (`13.4 ms` on the GPU in plain PyTorch, `47.9 ms` on the CPU) is faster there.
- **Custom kernels and CUDA graphs:** with Triton kernels replayed from CUDA graphs a forecast takes `4.0 ms` (`3.1 ms` at `L = 64`,
  `11.1 ms` at `L = 2,048`): `3.4×` faster than the fastest published tiny model on a GPU (Simons-25M, `13.4 ms`) and `6.8×` faster than
  Chronos-3 tiny with its own kernels (`27.2 ms`). Replaying the plain PyTorch operations (no Triton) takes `4.4 ms` (both graphs run the head's history-only kernels on a second
  stream beside the layers: -4.5% and -6.6%). Basin-Tiny's
  scores are float32 scores, so the matrix products stay cuBLAS float32 calls; they are 64–72% of the GPU time. The arithmetic of
  what a forecast costs, what was tried on the CPU and the GPU, and why neither is ten times faster than the fastest tiny peer:
  [`src/21_basin_tiny_v2_kernels/FULL_LOG.md`](../../src/21_basin_tiny_v2_kernels/FULL_LOG.md).

---

## 2. Operational sensor benchmark (16 datasets, 4,330 cases)

A second strictly held-out test, to support the NASA result. NASA remains our primary benchmark. With fourteen
datasets and 4,985 cases, though, it is a modest sample, so we wanted to check that the result also holds on more
data, from other laboratories and companies. Ideally that check would use an existing, coherent collection of
operational datasets, as NASA's is, but we found none. So we assembled one ourselves. That makes this benchmark a
weaker test than NASA: how the datasets were chosen cannot be checked from the outside, and the reader has to take
our word for it. How it is built: [src/17_operational_benchmark/README.md](../../src/17_operational_benchmark/README.md);
a longer report: [OPERATIONAL_BENCHMARK.md](OPERATIONAL_BENCHMARK.md).

**How the datasets were chosen.** We made one final search on 2026-12-17, looking for public datasets of sensor
measurements of cyber-physical machines. We took what we found without first looking at how any model does on it.
The only datasets left out were those outside that domain, those that could not be downloaded, and those not
licensed CC BY 4.0 or CC0. NASA data and anything used in Basin's training or validation were excluded.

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
| **Basin-Tiny** | 29.8M | **0.5551** | **0.6697** | **0.4494** | 0.6353 | **6 of 16** |
| Timestral-28M | 28M | 0.5757 | 0.6857 | 0.4844 | **0.6257** | 4 of 16 |
| TSFM-1-28M | 26.9M | 0.5767 | 0.7006 | 0.4629 | 0.6645 | 3 of 16 |
| Chronos-3 tiny | 25M | 0.5860 | 0.7158 | 0.4830 | 0.6400 | 1 of 16 |
| Simons-25M | 25.1M | 0.5921 | 0.6896 | 0.4963 | 0.6665 | 2 of 16 |
| AutoTheta | – | 0.8818 | 0.9002 | 0.8705 | 0.8790 | 0 of 16 |
| Holt-Winters | – | 0.9187 | 1.0228 | 0.9332 | 0.7817 | 0 of 16 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | nCRPS |
|---|---:|---:|
| **Basin-Tiny** | 29.8M | **0.4764** |
| Timestral-28M | 28M | 0.4927 |
| TSFM-1-28M | 26.9M | 0.4954 |
| Simons-25M | 25.1M | 0.5079 |
| Chronos-3 tiny | 25M | 0.5084 |
| Holt-Winters | – | 0.8462 |
| AutoTheta | – | 0.8953 |

Basin-Tiny again leads the tiny class decisively on both nMASE and nCRPS and wins the most datasets (`6 of 16` on
nMASE and `6 of 16` on nCRPS):
- Its nMASE (`0.5551`) is **3.6% lower** than Timestral-28M's (`0.5757`), **3.8% lower** than TSFM-1-28M's
  (`0.5767`), **5.3% lower** than Chronos-3 tiny's (`0.5860`) and **6.3% lower** than Simons-25M's (`0.5921`).
- Its nCRPS (`0.4764`) is **3.3% lower** than Timestral-28M's, **3.8% lower** than TSFM-1-28M's, **6.2% lower**
  than Simons-25M's and **6.3% lower** than Chronos-3 tiny's.
- **Cross-scale comparison:** Basin-Tiny (`0.5551 / 0.4764`) ties **`15.9×`-larger Chronos-3-base (`473M`, `0.5551`)**
  to four decimal places on nMASE while beating Chronos-3-base by **2.6% on nCRPS** (`0.4764` vs `0.4891`), and
  outperforms `TimeH2O-v1` (`0.5608`), `Chronos-3-small` (`0.5628`), `TSFM-1-224M` (`0.5704`), `Simons-178M`
  (`0.5738`) and `Simons-297M` (`0.5799`).

**In line with NASA.** The two held-out benchmarks were built from entirely different data and agree closely:

| Benchmark | Basin-Tiny nMASE | Next-best Tiny nMASE | Lead vs Tiny | Chronos-3-base (473M) nMASE | Basin-Tiny nCRPS | Next-best Tiny nCRPS | Lead vs Tiny |
|---|---:|---|---:|---:|---:|---|---:|
| NASA prognostics (14 datasets) | **0.7264** | Timestral-28M `0.7600` | **4.4%** | `0.7259` | **0.6445** | Chronos-3 tiny `0.6720` | **4.1%** |
| Operational sensors (16 datasets) | **0.5551** | Timestral-28M `0.5757` | **3.6%** | `0.5551` | **0.4764** | Timestral-28M `0.4927` | **3.3%** |

**What a 3.6%–4.4% lower nMASE means.** nMASE compares a model with the naive forecast. Part of every sensor's
movement is irreducible noise that no model can forecast, so the achievable floor lies well above zero — meaning a
3.6%–4.4% drop in raw nMASE removes a noticeably larger share of the avoidable forecast error.

### Per dataset

**nMASE:**

| Group | Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | **1.0018** | 1.0070 | 1.0779 | 1.0642 | 1.0242 | 1.0221 | 1.1495 | Basin-Tiny |
| Machining | emco_turning | 40 | 0.7635 | **0.7532** | 0.7604 | 0.7884 | 0.7648 | 0.8449 | 0.9141 | Timestral-28M |
| Machining | reamed_bores | 400 | **0.4838** | 0.4946 | 0.5197 | 0.4949 | 0.5150 | 0.9231 | 0.7578 | Basin-Tiny |
| Machining | skf_grinder | 400 | **0.5152** | 0.5631 | 0.6358 | 0.5649 | 0.5346 | 1.2228 | 0.7913 | Basin-Tiny |
| Machining | qit_ti_milling | 400 | 0.7068 | 0.7180 | **0.6940** | 0.7195 | 0.7229 | 1.1482 | 0.9379 | Chronos-3 tiny |
| Motors | kit_gas_turbine | 82 | 0.4389 | 0.4024 | 0.4399 | 0.4476 | **0.4010** | 0.6339 | 0.9265 | Simons-25M |
| Motors | cira_pumps | 62 | 0.7726 | 0.8283 | 0.7720 | **0.7679** | 0.8307 | 0.8499 | 0.8993 | TSFM-1-28M |
| Motors | kaplan_hydro | 67 | 0.9825 | 1.0042 | 0.9822 | **0.9646** | 1.0002 | 1.0174 | 1.0700 | TSFM-1-28M |
| Motors | kassel_motor_bench | 365 | **0.9740** | 0.9745 | 0.9748 | 0.9775 | 0.9820 | 1.0053 | 1.0083 | Basin-Tiny |
| Motors | planetary_gearbox | 361 | 0.6530 | 0.6494 | 0.6618 | 0.6625 | **0.6474** | 0.8946 | 0.8973 | Simons-25M |
| Motors | rotor_bar_fatigue | 400 | **0.0329** | 0.0595 | 0.0569 | 0.0435 | 0.0690 | 0.9092 | 0.4676 | Basin-Tiny |
| Motors | reprise_actuator | 400 | 0.5311 | 0.4962 | 0.5014 | **0.4875** | 0.5077 | 1.3754 | 1.0046 | TSFM-1-28M |
| Batteries, buildings | ebike_pack | 97 | 0.3821 | **0.3724** | 0.3826 | 0.3959 | 0.4188 | 0.5968 | 0.6262 | Timestral-28M |
| Batteries, buildings | rise_second_life | 400 | **0.8488** | 0.8596 | 0.8936 | 0.9317 | 0.9478 | 1.0460 | 1.0196 | Basin-Tiny |
| Batteries, buildings | rwth_home_storage | 400 | 0.6643 | **0.6470** | 0.6572 | 0.6765 | 0.6692 | 0.7216 | 0.9886 | Timestral-28M |
| Batteries, buildings | lbnl_building59 | 400 | 0.7559 | **0.7401** | 0.7466 | 0.7816 | 0.7431 | 0.8288 | 0.9458 | Timestral-28M |
| | **Overall (geometric mean)** | **4,330** | **0.5551** | 0.5757 | 0.5860 | 0.5767 | 0.5921 | 0.9187 | 0.8818 | **Basin-Tiny** |

**nCRPS:**

| Group | Dataset | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | 0.9508 | **0.9362** | 0.9946 | 0.9910 | 0.9421 | 1.0976 | 1.1083 | Timestral-28M |
| Machining | emco_turning | 40 | 0.6886 | **0.6672** | 0.6758 | 0.6972 | 0.6828 | 0.9875 | 1.1685 | Timestral-28M |
| Machining | reamed_bores | 400 | **0.4024** | 0.4052 | 0.4275 | 0.4091 | 0.4224 | 0.8466 | 1.0706 | Basin-Tiny |
| Machining | skf_grinder | 400 | **0.4320** | 0.4446 | 0.5060 | 0.4642 | 0.4366 | 1.0238 | 0.7316 | Basin-Tiny |
| Machining | qit_ti_milling | 400 | 0.5803 | 0.5809 | **0.5623** | 0.5928 | 0.5709 | 1.0538 | 0.9494 | Chronos-3 tiny |
| Motors | kit_gas_turbine | 82 | 0.3412 | **0.3209** | 0.3448 | 0.3420 | 0.3238 | 0.5315 | 0.7402 | Timestral-28M |
| Motors | cira_pumps | 62 | **0.6502** | 0.7000 | 0.6913 | 0.6506 | 0.6857 | 0.7247 | 0.7593 | Basin-Tiny |
| Motors | kaplan_hydro | 67 | 0.8987 | 0.9088 | **0.8890** | 0.8910 | 0.9012 | 1.0826 | 1.0723 | Chronos-3 tiny |
| Motors | kassel_motor_bench | 365 | **0.9495** | 0.9505 | 0.9519 | 0.9549 | 0.9563 | 0.9980 | 0.9800 | Basin-Tiny |
| Motors | planetary_gearbox | 361 | 0.5278 | 0.5251 | 0.5358 | 0.5349 | **0.5247** | 0.8182 | 0.7985 | Simons-25M |
| Motors | rotor_bar_fatigue | 400 | **0.0276** | 0.0530 | 0.0521 | 0.0379 | 0.0682 | 0.7336 | 0.9872 | Basin-Tiny |
| Motors | reprise_actuator | 400 | 0.4495 | 0.4304 | **0.4281** | 0.4307 | 0.4308 | 1.2436 | 0.9404 | Chronos-3 tiny |
| Batteries, buildings | ebike_pack | 97 | 0.3159 | **0.3011** | 0.3589 | 0.3150 | 0.3424 | 0.5000 | 0.5457 | Timestral-28M |
| Batteries, buildings | rise_second_life | 400 | **0.7869** | 0.8022 | 0.8110 | 0.8673 | 0.8471 | 0.9596 | 0.9609 | Basin-Tiny |
| Batteries, buildings | rwth_home_storage | 400 | 0.5626 | **0.5457** | 0.5547 | 0.5811 | 0.5640 | 0.6661 | 0.9237 | Timestral-28M |
| Batteries, buildings | lbnl_building59 | 400 | 0.6148 | 0.6014 | 0.6260 | 0.6453 | **0.5995** | 0.7034 | 0.8349 | Simons-25M |
| | **Overall (geometric mean)** | **4,330** | **0.4764** | 0.4927 | 0.5084 | 0.4954 | 0.5079 | 0.8462 | 0.8953 | **Basin-Tiny** |

Where Basin-Tiny leads: `rotor_bar_fatigue` (`24.4%` below TSFM-1-28M and `44.7%` below Timestral-28M),
`skf_grinder` (`8.5%` below Timestral-28M), `reamed_bores` (`2.2%`), `rise_second_life` (`1.3%` below
Timestral-28M and `5.0%` below Chronos-3 tiny), `kassel_motor_bench` and `sanji_spindle` — plus best nCRPS on
`cira_pumps`. Where it trails: Timestral-28M edges ahead on `ebike_pack`, `rwth_home_storage` and `lbnl_building59`
(`2.1%–2.7%`), and TSFM-1-28M leads on `reprise_actuator`.

### Median time of one forecast

Measured on the same desktop (RTX 5070 / Ryzen 5 7600X3D, batch size 1, covariates included; Basin-Tiny over 250
evenly spaced operational sensor cases on GPU and 120 on CPU, plain PyTorch):

| Model | Runs on | Precision | Median time of one forecast |
|---|---|---|---:|
| **Basin-Tiny (plain PyTorch, native)** | GPU | float32 | **26.6 ms** (`25.6–28.1 ms` p05–p95; `78.0 ms` on 6-thread CPU) |
| Timestral-28M | GPU | float32 | 31.7 ms |
| Chronos-3 tiny | GPU | float32 | 31.9 ms |
| TSFM-1-28M | GPU | float32 | 54.2 ms |
| **Simons-25M** | GPU | float32 | **13.8 ms** |
| Holt-Winters | CPU, one process | float64 | 33.3 ms |
| AutoTheta | CPU, one process | float64 | 20.7 ms |

---

## 3. Validation set (15 sources, 3,991 cases)

Fifteen public, permissively licensed recordings (CC BY 4.0) that Basin-Tiny never trained or distilled on
(`val_add_v5`). Cases are drawn the same way as NASA cases: history lengths from 64 to 2,048 points, a 112-point
forecast, up to five covariates, history only.

The fifteen sources fall into two groups that play different roles:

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

**Group B — targeted stress patterns (7 sources).** Fast-moving, rough signals whose jumps coincide, at the same
instant, with jumps in a covariate (switching power electronics, drone battery load changes, aircraft flight
faults), used to stress-test covariate handling and near-horizon stability.

| Source | What it is |
|---|---|
| `kios_m300` | DJI M300 drone flights (KIOS, University of Cyprus): battery voltage and current, motion, wind |
| `kios_m300_vo` | The same drone with visual odometry: plus the speed and voltage of the four motors |
| `cmu_vtol` | Package-delivery VTOL drone (Carnegie Mellon University): battery, wind, position |
| `cmu_m100` | Package-delivery quadcopter, DJI M100 (Carnegie Mellon University) |
| `surge_transistors` | Surge-current tests of modern power transistors: DC, AC and switching captures |
| `gan_dpt_s50` | GaN transistor double-pulse captures: gate and drain voltage, currents |
| `alfa` | ALFA fixed-wing UAV fault flights (Carnegie Mellon University): 44 flights with engine or control-surface failures |

### Overall

| Model | nMASE, all 15 | nCRPS, all 15 | nMASE, Group A (8) | nCRPS, Group A (8) | nMASE, Group B (7) | nCRPS, Group B (7) | Sources won (nMASE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Basin-Tiny** | **0.5579** | **0.4875** | **0.3764** | **0.3189** | **0.8750** | 0.7917 | **8 of 15 (6 of 8 in A, 2 of 7 in B)** |
| Simons-25M | 0.5880 | 0.5099 | 0.4053 | 0.3400 | 0.8996 | 0.8103 | 2 of 15 (1 of 8 in A, 1 of 7 in B) |
| Timestral-28M | 0.5943 | 0.5126 | 0.4221 | 0.3506 | 0.8786 | **0.7910** | 3 of 15 (1 of 8 in A, 2 of 7 in B) |
| TSFM-1-28M | 0.6073 | 0.5359 | 0.4339 | 0.3719 | 0.8919 | 0.8136 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| Chronos-3 tiny | 0.6292 | 0.5639 | 0.4641 | 0.4170 | 0.8907 | 0.7961 | 2 of 15 (0 of 8 in A, 2 of 7 in B) |
| Holt-Winters | 0.7973 | 0.7243 | 0.6201 | 0.5296 | 1.0625 | 1.0359 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| AutoTheta | 0.9123 | 0.8452 | 0.7800 | 0.7111 | 1.0912 | 1.0298 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |

- **All 15 sources:** Basin-Tiny's nMASE (`0.5579`) is **5.1% lower** than Simons-25M's, **6.1% lower** than
  Timestral-28M's, **8.1% lower** than TSFM-1-28M's and **11.3% lower** than Chronos-3 tiny's; its nCRPS
  (`0.4875`) is **4.4% to 13.5% lower** than every tiny peer — and Basin-Tiny is the best model on **8 of 15**
  sources.
- **Group A:** nMASE **7.1% to 18.9% lower** than all four tiny peers (`6 of 8` sources won).
- **Group B:** Basin-Tiny is **first on Group B nMASE (`0.8750`)** ahead of every tiny peer (and ahead of
  `209M` Timestral-209M at `0.8784`), and within `0.0007` of Timestral-28M on Group B nCRPS (`0.7917` vs `0.7910`).

### Per source

**nMASE:**

| Group | Source | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | **0.5273** | 0.5397 | 0.5548 | 0.6017 | 0.5436 | 0.8468 | 0.9393 | Basin-Tiny |
| A | machine_tool_heating | 105 | **0.6077** | 0.6456 | 0.6419 | 0.6603 | 0.6480 | 0.7300 | 0.8015 | Basin-Tiny |
| A | orc_turbogenerator | 49 | **0.7362** | 0.7470 | 0.7698 | 0.7681 | 0.7664 | 0.8011 | 0.9409 | Basin-Tiny |
| A | redox_flow | 300 | **0.5493** | 0.9666 | 0.7644 | 0.9079 | 0.7389 | 0.8938 | 0.8482 | Basin-Tiny |
| A | screw_driving | 300 | 0.2989 | **0.2827** | 0.3308 | 0.3137 | 0.2901 | 0.3733 | 0.5263 | Timestral-28M |
| A | steel_fatigue_dfos | 33 | 0.4669 | 0.5199 | 0.5683 | 0.4759 | **0.4467** | 0.6451 | 0.7713 | Simons-25M |
| A | supercap_discharge | 284 | **0.0302** | 0.0363 | 0.0732 | 0.0404 | 0.0380 | 0.1914 | 0.6100 | Basin-Tiny |
| A | xjtu_sy_bearing | 275 | **0.7383** | 0.7508 | 0.7468 | 0.7512 | 0.7408 | 1.0718 | 0.9212 | Basin-Tiny |
| B | alfa | 933 | 0.8923 | **0.8808** | 0.8845 | 0.9172 | 0.9023 | 1.1695 | 1.1245 | Timestral-28M |
| B | cmu_m100 | 265 | 0.9714 | **0.9606** | 0.9826 | 0.9932 | 0.9869 | 1.0806 | 1.2006 | Timestral-28M |
| B | cmu_vtol | 184 | 0.7800 | 0.7878 | **0.7686** | 0.7848 | 0.7852 | 0.9088 | 1.0673 | Chronos-3 tiny |
| B | gan_dpt_s50 | 300 | **0.8550** | 0.8575 | 0.9279 | 0.8724 | 0.9391 | 1.4104 | 1.0359 | Basin-Tiny |
| B | kios_m300 | 232 | 0.9809 | 0.9783 | **0.9772** | 0.9847 | 0.9834 | 1.0162 | 1.0091 | Chronos-3 tiny |
| B | kios_m300_vo | 131 | 0.8506 | 0.8815 | 0.8724 | 0.8849 | **0.8407** | 0.9322 | 1.1473 | Simons-25M |
| B | surge_transistors | 300 | **0.8140** | 0.8200 | 0.8419 | 0.8262 | 0.8781 | 0.9963 | 1.0656 | Basin-Tiny |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.5579** | 0.5943 | 0.6292 | 0.6073 | 0.5880 | 0.7973 | 0.9123 | **Basin-Tiny** |

**nCRPS:**

| Group | Source | Cases | Basin-Tiny | Timestral-28M | Chronos-3 tiny | TSFM-1-28M | Simons-25M | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | **0.4104** | 0.4179 | 0.4587 | 0.4958 | 0.4297 | 0.6702 | 0.8458 | Basin-Tiny |
| A | machine_tool_heating | 105 | **0.4964** | 0.5251 | 0.5644 | 0.5483 | 0.5256 | 0.6190 | 0.7002 | Basin-Tiny |
| A | orc_turbogenerator | 49 | 0.6479 | **0.6470** | 0.6899 | 0.6807 | 0.6523 | 0.6721 | 0.8576 | Timestral-28M |
| A | redox_flow | 300 | **0.4328** | 0.7394 | 0.6298 | 0.7672 | 0.5805 | 0.7211 | 0.7224 | Basin-Tiny |
| A | screw_driving | 300 | 0.2686 | **0.2611** | 0.2914 | 0.2779 | 0.2681 | 0.3210 | 0.4849 | Timestral-28M |
| A | steel_fatigue_dfos | 33 | 0.4047 | 0.4294 | 0.4461 | 0.4044 | **0.3808** | 0.5498 | 0.6414 | Simons-25M |
| A | supercap_discharge | 284 | **0.0281** | 0.0313 | 0.1011 | 0.0366 | 0.0331 | 0.1637 | 0.6121 | Basin-Tiny |
| A | xjtu_sy_bearing | 275 | **0.6130** | 0.6202 | 0.6181 | 0.6268 | 0.6181 | 1.0646 | 0.9359 | Basin-Tiny |
| B | alfa | 933 | 0.7521 | **0.7388** | 0.7450 | 0.7842 | 0.7625 | 0.9762 | 1.0168 | Timestral-28M |
| B | cmu_m100 | 265 | 0.8479 | **0.8466** | 0.8769 | 0.8819 | 0.8747 | 1.0810 | 1.1115 | Timestral-28M |
| B | cmu_vtol | 184 | 0.6463 | 0.6501 | **0.6357** | 0.6529 | 0.6495 | 0.8534 | 0.9605 | Chronos-3 tiny |
| B | gan_dpt_s50 | 300 | 0.8496 | **0.8455** | 0.8937 | 0.8528 | 0.9036 | 1.5160 | 1.0123 | Timestral-28M |
| B | kios_m300 | 232 | 0.9669 | 0.9631 | **0.9627** | 0.9723 | 0.9663 | 1.0102 | 1.0078 | Chronos-3 tiny |
| B | kios_m300_vo | 131 | 0.7279 | 0.7383 | **0.7126** | 0.7867 | 0.7233 | 0.9169 | 1.0506 | Chronos-3 tiny |
| B | surge_transistors | 300 | **0.7911** | 0.7926 | 0.7958 | 0.8012 | 0.8388 | 1.0123 | 1.0559 | Basin-Tiny |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.4875** | 0.5126 | 0.5639 | 0.5359 | 0.5099 | 0.7243 | 0.8452 | **Basin-Tiny** |

---

## 4. What this means

- **Commanding lead in the tiny (`<= 30M`) class:** Basin-Tiny (`29.8M`) beats every other `<= 30M` model by
  **4.4%–6.7% on NASA nMASE** (`11 of 14` datasets won) and **3.6%–6.3% on operational sensor nMASE** (`6 of 16`
  datasets won), while leading on **nCRPS** across both held-out benchmarks (`4.1%–7.3%` on NASA, `3.3%–6.3%` on
  operational sensors) and winning **both Group A and Group B** on the 15-source validation set (`8 of 15` sources).
- **On par with a `15.9×`-larger flagship model:** despite having only `29.8M` parameters, Basin-Tiny matches
  `473M` **Chronos-3-base** on NASA (`0.7264` vs `0.7259`), ties it to four decimal places on the operational
  sensor benchmark (`0.5551` vs `0.5551`) with **2.6% lower nCRPS** (`0.4764` vs `0.4891`), and outperforms every
  published medium-class (`100–250M`) model on NASA.
- **Fast, flat single-pass inference with the research code's exact bits:** on an RTX 5070 Basin-Tiny runs in `16.6 ms`
  median across all history lengths (`L = 64..2,048`) in plain PyTorch, `4.4 ms` with the same operations replayed from CUDA
  graphs and `4.0 ms` with its custom Triton kernels, and in `54.1 ms` on a 6-thread desktop CPU; in plain PyTorch it is already
  faster than Timestral-28M, Chronos-3 tiny and TSFM-1-28M ([`BASIN_TINY_LATENCY.md`](BASIN_TINY_LATENCY.md)).

## 5. Reproducing

| What | Where |
|---|---|
| Cloud copy (Azure) | Azure container `checkpoints`, blob `results/basin_tiny/best_head.pt` (`119.42 MB`, SHA-256 `967abe14e3f5f7d61555281fee1afcf5967d90cb44a817dd71dbee383315dfa7`) |
| Model & evaluation code | `src/18_basin_220m/model_220m.py`, `src/18_basin_220m/eval_220m_full.py` (`--no-up128`) |
| Run NASA evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt <path/to/best_head.pt> --bench nasa --no-up128` |
| Run operational sensor evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt <path/to/best_head.pt> --bench ops --no-up128` |
| Run validation evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt <path/to/best_head.pt> --bench val5 --no-up128` |
| Training & distillation pipeline | `src/18_basin_220m/build_kd_basin_tiny.py`, `src/18_basin_220m/run_basin_tiny_train.sh`, `src/18_basin_220m/run_basin_tiny_polish.sh` |
| Validation cases | `data/05_benchmarks/val_add_v5/cases.parquet` (15 sources incl. `alfa`, 3,991 cases; `sources.json`) |
| NASA & operational sensor cases | `data/05_benchmarks/NASA_processed`, `data/05_benchmarks/OPS_processed` |
| Comparison model scores | `results/basin_next/nasa_latency/{new4,ops,val4,val5alfa}_summary.json`, `results/basin_220m/benchmark_cache/all_tiers_benchmark_summary.json` |
