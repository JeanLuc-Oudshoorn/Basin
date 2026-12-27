# Basin-215M — Benchmark Results (medium category, `100–250M` parameters)

**Date:** 2026-12-27
**Model:** Basin-215M (`basin_215m_v9_grand`, checkpoint `best_head.pt`, `214,713,792` parameters, native single-pass inference).
The architecture is described in [BASIN_MEDIUM_ARCHITECTURE.md](../BASIN_MEDIUM_ARCHITECTURE.md).
**Compared with:** the five published time-series foundation models in the medium (`100–250M`) class —
Chronos-3-small (`amazon/chronos-3-small`, `156M`), Timestral-209M (`mistralai/Timestral-209M`, `209M`),
TSFM-1-224M (`CelMind/predict-ai-tsfm-1`, `224M`), Simons-178M (`abel-lab/Simons-178M`, `178M`) and
TimeH2O-v1 (`h2oai/timeh2o-v1`, `108.8M`) — plus two larger published models (`>250M`), Chronos-3-base
(`amazon/chronos-3-base`, `473M`, `2.2×` larger than Basin-215M) and Simons-297M (`abel-lab/Simons-297M`, `297M`),
and two classical models, Holt-Winters and AutoTheta.

Basin-215M is built for the same job as [Basin-Tiny](BASIN_TINY_BENCHMARK.md): forecasting **sensor measurements of
cyber-physical systems** — bearings, milling and other machine tools, batteries and power electronics, thermal and
fluid processes, structures under fatigue — with higher accuracy than Basin-Tiny while remaining small enough to run
on a modern CPU. All the benchmarks below consist of exactly that kind of data.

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
- Basin-215M runs as one model with one setting for every case: native single-pass mirror symmetry (`up128=False`),
  covariates on, no upsampling, no ensemble, no per-dataset tuning.
- **Bold** marks the best model on a row or column of a table, among the ten models of that table. The "Best"
  column names the best model on that row.

## All three test sets are held out from training

None of the NASA datasets, the operational sensor benchmark's datasets or the validation sources were trained on or
distilled on. No table from any of them is in Basin-215M's training data or knowledge-distillation corpus.

They differ in how they were used:

- **NASA prognostics benchmark — strictly held out.** Used to report unbiased held-out results; never trained or
  distilled on.
- **Operational sensor benchmark — strictly held out.** Built independently from sixteen other public datasets to
  double-check the NASA result on more data; never trained or distilled on.
- **Validation set — held out from training, but used for development.** We looked at its scores repeatedly to
  choose between architectures, data mixes, checkpoints and head calibration. Its numbers are therefore somewhat
  optimistic for Basin-215M, because they were the ones we steered by. The NASA and operational sensor benchmarks
  are the unbiased tests.

---

## 1. NASA prognostics benchmark (14 datasets, 4,985 cases)

Real measurements from the NASA Prognostics Data Repository: batteries, bearings, a milling machine, turbofan
engines on the test stand and in flight, power transistors, capacitors, composite coupons, riveted joints and a
satellite power system, most run until they fail. How the benchmark is built: [src/14_nasa_benchmark/README.md](../../src/14_nasa_benchmark/README.md).

### Overall

**nMASE** (median forecast):

| Model | Parameters | Class | nMASE | Datasets won (nMASE) |
|---|---:|---|---:|---:|
| **Basin-215M** | 214.7M | Medium | **0.7128** | **5 of 14** |
| Chronos-3-base | 473M | Large | 0.7259 | 3 of 14 |
| Chronos-3-small | 156M | Medium | 0.7322 | 2 of 14 |
| Timestral-209M | 209M | Medium | 0.7384 | 3 of 14 |
| Simons-178M | 178M | Medium | 0.7666 | 0 of 14 |
| TSFM-1-224M | 224M | Medium | 0.7697 | 1 of 14 |
| Simons-297M | 297M | Large | 0.7706 | 0 of 14 |
| TimeH2O-v1 | 108.8M | Medium | 0.7730 | 0 of 14 |
| Holt-Winters | – | Classical | 1.0294 | 0 of 14 |
| AutoTheta | – | Classical | 1.0515 | 0 of 14 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | Class | nCRPS |
|---|---:|---|---:|
| **Basin-215M** | 214.7M | Medium | **0.6330** |
| Chronos-3-base | 473M | Large | 0.6385 |
| Chronos-3-small | 156M | Medium | 0.6496 |
| Timestral-209M | 209M | Medium | 0.6555 |
| Simons-178M | 178M | Medium | 0.6761 |
| TimeH2O-v1 | 108.8M | Medium | 0.6806 |
| Simons-297M | 297M | Large | 0.6820 |
| TSFM-1-224M | 224M | Medium | 0.6878 |
| AutoTheta | – | Classical | 1.0152 |
| Holt-Winters | – | Classical | 1.0489 |

Basin-215M has the lowest overall nMASE and nCRPS of all ten models and is the best model on the most datasets
(5 of 14 on nMASE, 7 of 14 on nCRPS). It beats **Chronos-3-base** (473M parameters — **2.2 times larger**) by
**1.8% on nMASE** (0.7128 against 0.7259) and **0.9% on nCRPS** (0.6330 against 0.6385).

Excluding the two larger models (`>250M`, Chronos-3-base and Simons-297M) to compare strictly within the medium
(`100–250M`) class widens the gap further: Basin-215M's nMASE is **2.7% lower** than Chronos-3-small's (0.7322),
**3.5% lower** than Timestral-209M's (0.7384), **7.0% lower** than Simons-178M's, **7.4% lower** than
TSFM-1-224M's and **7.8% lower** than TimeH2O-v1's — and it is the best model on **6 of 14** datasets in that
class. Its nCRPS is 2.6% lower than Chronos-3-small's and 3.4% lower than Timestral-209M's. Compared with
Basin-Tiny (`0.7449 / 0.6672`), scaling to 214.7M cuts NASA nMASE by 4.3% and nCRPS by 5.1%.

How the comparison models were run:

- All seven pretrained comparison models were run through their own official packages with default settings in
  float32 (`chronos-forecasting`, `mistral-ts`, `predictai-tsfm`, `simons-forecasting`, `timeh2o`), with the same
  covariate handling as in [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md) (past covariates for Chronos-3,
  Timestral, TSFM-1 and TimeH2O-v1; joint multivariate series for Simons; no model sees future covariates).
- Holt-Winters and AutoTheta are the same classical CPU baselines from `src/14_nasa_benchmark/classical_models.py`
  as in [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md), scored under the same single-value naive convention.

### Per dataset

**nMASE:**

| Dataset | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8729** | 0.8841 | 0.8840 | 0.8893 | 0.9076 | 0.9177 | 0.9092 | 0.9093 | 0.9988 | 1.0154 | Basin-215M |
| battery_hirf | 400 | 0.8464 | 0.8693 | 0.8623 | 0.8668 | 0.8874 | **0.8313** | 0.8859 | 0.8351 | 0.8537 | 1.0719 | TSFM-1-224M |
| battery_random_walk | 400 | 0.9605 | **0.9593** | 0.9599 | 0.9609 | 0.9656 | 0.9638 | 0.9640 | 0.9635 | 0.9814 | 0.9962 | Chronos-3-base |
| bearings_ims | 400 | 0.6894 | 0.6762 | **0.6751** | 0.6832 | 0.6847 | 0.6898 | 0.6841 | 0.6876 | 0.8299 | 0.8303 | Chronos-3-small |
| capacitor_stress | 400 | **0.8764** | 0.9332 | 0.9193 | 0.9419 | 0.9542 | 0.9488 | 0.9646 | 0.9535 | 0.9995 | 1.2872 | Basin-215M |
| composites | 400 | 0.4931 | 0.5119 | 0.5822 | **0.4704** | 0.5468 | 0.5934 | 0.5404 | 0.5444 | 1.9824 | 1.0467 | Timestral-209M |
| femto_bearing | 400 | **0.7477** | 0.7507 | 0.7482 | 0.7644 | 0.7650 | 0.7655 | 0.7679 | 0.7716 | 0.8808 | 0.8554 | Basin-215M |
| igbt_aging | 223 | **0.6044** | 0.7563 | 0.7455 | 0.7145 | 0.7812 | 0.7349 | 0.7840 | 0.8389 | 1.0998 | 1.5280 | Basin-215M |
| lap_joint_cracks | 236 | 0.4118 | 0.3896 | **0.3878** | 0.5145 | 0.5776 | 0.6283 | 0.6407 | 0.5568 | 2.1575 | 1.0052 | Chronos-3-small |
| milling | 400 | 0.4240 | **0.3981** | 0.4012 | 0.4208 | 0.4424 | 0.4514 | 0.4278 | 0.4427 | 0.8248 | 0.8410 | Chronos-3-base |
| mosfet_aging | 400 | 0.9267 | 0.9393 | 0.9457 | **0.9258** | 0.9273 | 0.9621 | 0.9263 | 0.9326 | 0.9757 | 1.7719 | Timestral-209M |
| satellite_power | 126 | **0.9626** | 0.9655 | 0.9843 | 0.9765 | 0.9789 | 0.9731 | 0.9821 | 1.0680 | 0.9990 | 1.0467 | Basin-215M |
| turbofan | 400 | 0.8048 | **0.8008** | 0.8054 | 0.8224 | 0.8269 | 0.8165 | 0.8260 | 0.8385 | 0.8556 | 0.8820 | Chronos-3-base |
| turbofan_flights | 400 | 0.7295 | 0.7405 | 0.7402 | **0.7269** | 0.7598 | 0.7355 | 0.7581 | 0.7821 | 0.7587 | 0.9218 | Timestral-209M |
| **Overall (geometric mean)** | **4,985** | **0.7128** | 0.7259 | 0.7322 | 0.7384 | 0.7666 | 0.7697 | 0.7706 | 0.7730 | 1.0294 | 1.0515 | **Basin-215M** |

**nCRPS:**

| Dataset | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| battery_aging | 400 | **0.8396** | 0.8607 | 0.8533 | 0.8633 | 0.8792 | 0.8938 | 0.8816 | 0.8767 | 1.0673 | 1.0191 | Basin-215M |
| battery_hirf | 400 | 0.7374 | 0.7354 | 0.7230 | 0.7475 | 0.7463 | 0.7256 | 0.7505 | **0.7153** | 0.8908 | 0.9933 | TimeH2O-v1 |
| battery_random_walk | 400 | **0.9488** | 0.9607 | 0.9515 | 0.9495 | 0.9537 | 0.9554 | 0.9528 | 0.9521 | 0.9830 | 0.9893 | Basin-215M |
| bearings_ims | 400 | 0.5376 | **0.5293** | 0.5294 | 0.5331 | 0.5345 | 0.5380 | 0.5340 | 0.5385 | 0.8150 | 0.7545 | Chronos-3-base |
| capacitor_stress | 400 | **0.8105** | 0.8469 | 0.8176 | 0.8644 | 0.8752 | 0.9026 | 0.8930 | 0.8723 | 0.9359 | 1.1818 | Basin-215M |
| composites | 400 | 0.4268 | 0.4250 | 0.5087 | **0.4101** | 0.4726 | 0.5205 | 0.4726 | 0.4519 | 1.9171 | 1.1224 | Timestral-209M |
| femto_bearing | 400 | **0.6368** | 0.6420 | 0.6387 | 0.6529 | 0.6508 | 0.6528 | 0.6550 | 0.6565 | 0.8873 | 0.8800 | Basin-215M |
| igbt_aging | 223 | **0.5801** | 0.6659 | 0.6801 | 0.6259 | 0.7223 | 0.6904 | 0.7453 | 0.7923 | 1.3436 | 1.5344 | Basin-215M |
| lap_joint_cracks | 236 | 0.3424 | **0.3184** | 0.3367 | 0.4464 | 0.4778 | 0.5537 | 0.5267 | 0.4421 | 1.9192 | 1.0144 | Chronos-3-base |
| milling | 400 | 0.3637 | **0.3417** | 0.3483 | 0.3654 | 0.3690 | 0.3813 | 0.3617 | 0.3742 | 0.7624 | 0.8503 | Chronos-3-base |
| mosfet_aging | 400 | **0.8612** | 0.8809 | 0.9081 | 0.8891 | 0.8810 | 0.8896 | 0.8678 | 0.9005 | 1.4968 | 1.6974 | Basin-215M |
| satellite_power | 126 | **0.9586** | 0.9811 | 0.9916 | 0.9737 | 0.9795 | 0.9615 | 0.9806 | 1.0543 | 1.1612 | 1.0442 | Basin-215M |
| turbofan | 400 | 0.6324 | **0.6250** | 0.6301 | 0.6435 | 0.6490 | 0.6397 | 0.6476 | 0.6575 | 0.6754 | 0.7132 | Chronos-3-base |
| turbofan_flights | 400 | 0.6313 | 0.6437 | 0.6376 | **0.6286** | 0.6498 | 0.6499 | 0.6465 | 0.6717 | 0.6972 | 0.8374 | Timestral-209M |
| **Overall (geometric mean)** | **4,985** | **0.6330** | 0.6385 | 0.6496 | 0.6555 | 0.6761 | 0.6878 | 0.6820 | 0.6806 | 1.0489 | 1.0152 | **Basin-215M** |

Where Basin-215M leads, it often leads by a decisive margin: `igbt_aging` (15% below Timestral-209M and 20% below
Chronos-3-base), `capacitor_stress` (4.7% below Chronos-3-small and 6.1% below Chronos-3-base), `battery_aging`
(1.3%), `satellite_power` and `femto_bearing`. Basin-215M also closes the historic weaknesses of Basin-Tiny: on
`mosfet_aging` it sits within 0.0009 of the best nMASE (0.9267 against Timestral-209M's 0.9258) and achieves the
**best nCRPS of all ten models** (0.8612 against Basin-Tiny's 0.9902); on `battery_hirf` it beats Chronos-3-base,
Chronos-3-small and Timestral-209M by 2–3%. Where it trails, several gaps are razor-thin (`battery_random_walk`
+0.0012, `turbofan_flights` +0.0026, `turbofan` +0.0040); the main remaining gaps are on `milling`,
`lap_joint_cracks`, `composites` and `bearings_ims`.

### Median time of one forecast

Measured on a 200-case stratified sample of the NASA benchmark (one case per call, batch size 1, GPU synchronised
before and after each call, covariates included, RTX 5070; CPU measured on 24 NASA cases, Ryzen 5 7600X3D, 6
threads), with **plain PyTorch and no custom kernels or CUDA graphs**:

| Mode | Runs on | Precision | Median time of one forecast | 5th–95th percentile |
|---|---|---|---:|---:|
| **Basin-215M (plain PyTorch, native)** | GPU (RTX 5070) | float32 | **30.0 ms** | 28.2–66.2 ms |
| Basin-215M (plain PyTorch, native) | GPU (RTX 5070) | bf16 | 32.5 ms | 31.0–37.4 ms |
| Basin-215M (plain PyTorch, native) | CPU (Ryzen 5 7600X3D, 6 threads) | float32 | 339.5 ms | 152.6–757.2 ms (p10–p90) |

- Because Basin-215M runs natively in a single forward pass with no short-context upsampling calls, even its
  un-optimized plain-PyTorch GPU median (**30.0 ms** in float32) is faster than plain-PyTorch Timestral-28M
  (35.6 ms) and Chronos-3 tiny (36.4 ms) on the same GPU — despite having roughly 7–8× more parameters.
- By history length in float32 on GPU: 28.5 ms at `L = 64`, 29.1 ms at `L = 128`, 29.6 ms at `L = 256`, 34.1 ms at
  `L = 512`, 39.2 ms at `L = 1,024` and 65.9 ms at `L = 2,048` (in bf16, `L = 2,048` stays at 35.4 ms).
- On a standard desktop CPU without a GPU, one forecast takes about a third of a second (339.5 ms median).

---

## 2. Operational sensor benchmark (16 datasets, 4,330 cases)

A second strictly held-out test, to support the NASA result. NASA remains our primary benchmark. With fourteen
datasets and 4,985 cases, though, it is a modest sample, so we wanted to check that the result also holds on more
data, from other laboratories and companies. Ideally that check would use an existing, coherent collection of
operational datasets, as NASA's is, but we found none. So we assembled one ourselves. That makes this benchmark a
weaker test than NASA: the datasets come from independent sources with no single unifying collection behind them,
how they were chosen cannot be checked from the outside, and the reader has to take our word for it. How it is
built: [src/17_operational_benchmark/README.md](../../src/17_operational_benchmark/README.md); a longer report:
[OPERATIONAL_BENCHMARK.md](OPERATIONAL_BENCHMARK.md).

**How the datasets were chosen.** We made one final search on 2026-12-17, before Basin-215M training began, looking
for public datasets of sensor measurements of cyber-physical machines. We took what we found without first looking
at how any model does on it. The only datasets left out were those outside that domain, those that could not be
downloaded, and those not licensed CC BY 4.0 or CC0. NASA data and anything used in Basin's training or validation
were excluded. The sixteen datasets fall into three groups:

- **Machining (5):** a milling spindle, CNC turning, reaming, a bearing ring grinder, an end mill in titanium.
- **Motors, pumps, turbines and drives (7):** a micro gas turbine, centrifugal pumps, Kaplan turbines, a motor
  test bench, a planetary gearbox, an induction motor with a breaking rotor bar, an aircraft actuator.
- **Batteries and buildings (4):** an e-bike battery pack, second-life battery storage, home storage systems, an
  office building.

Cases are drawn and scored by the NASA benchmark's own code, unchanged and with the same settings. Every model is
run exactly as in section 1, with the same covariate handling.

### Overall

**nMASE** (median forecast):

| Model | Parameters | Class | nMASE | Machining (5) | Motors, pumps, turbines, drives (7) | Batteries, buildings (4) | Datasets won (nMASE) |
|---|---:|---|---:|---:|---:|---:|---:|
| **Basin-215M** | 214.7M | Medium | **0.5425** | **0.6546** | **0.4359** | 0.6291 | **5 of 16** |
| Timestral-209M | 209M | Medium | 0.5493 | 0.6581 | 0.4487 | **0.6243** | 4 of 16 |
| Chronos-3-base | 473M | Large | 0.5551 | 0.6776 | 0.4444 | 0.6386 | 1 of 16 |
| TimeH2O-v1 | 108.8M | Medium | 0.5608 | 0.6855 | 0.4377 | 0.6733 | 3 of 16 |
| Chronos-3-small | 156M | Medium | 0.5628 | 0.6811 | 0.4587 | 0.6340 | 2 of 16 |
| TSFM-1-224M | 224M | Medium | 0.5704 | 0.6914 | 0.4524 | 0.6729 | 1 of 16 |
| Simons-178M | 178M | Medium | 0.5738 | 0.6730 | 0.4730 | 0.6590 | 0 of 16 |
| Simons-297M | 297M | Large | 0.5799 | 0.6737 | 0.4799 | 0.6698 | 0 of 16 |
| AutoTheta | – | Classical | 0.8818 | 0.9002 | 0.8705 | 0.8790 | 0 of 16 |
| Holt-Winters | – | Classical | 0.9187 | 1.0228 | 0.9332 | 0.7817 | 0 of 16 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | Class | nCRPS |
|---|---:|---|---:|
| **Basin-215M** | 214.7M | Medium | **0.4631** |
| Timestral-209M | 209M | Medium | 0.4670 |
| TimeH2O-v1 | 108.8M | Medium | 0.4749 |
| Chronos-3-base | 473M | Large | 0.4891 |
| TSFM-1-224M | 224M | Medium | 0.4891 |
| Simons-297M | 297M | Large | 0.4957 |
| Simons-178M | 178M | Medium | 0.4961 |
| Chronos-3-small | 156M | Medium | 0.5102 |
| Holt-Winters | – | Classical | 0.8462 |
| AutoTheta | – | Classical | 0.8953 |

Basin-215M has the best overall nMASE and nCRPS of all ten models and wins the most datasets (5 of 16 overall;
6 of 16 within the medium class). Its nMASE is **1.2% lower** than Timestral-209M's, **2.3% lower** than
Chronos-3-base's (473M), **3.3% lower** than TimeH2O-v1's, **3.6% lower** than Chronos-3-small's, **4.9% lower**
than TSFM-1-224M's, **5.5% lower** than Simons-178M's and **6.5% lower** than Simons-297M's. On nCRPS it is
**0.8% lower** than Timestral-209M, **5.3% lower** than Chronos-3-base and **9.2% lower** than Chronos-3-small.
It leads both Machining and Motors, pumps, turbines and drives, and sits second on Batteries and buildings (0.8%
behind Timestral-209M).

**In line with NASA.** The two held-out benchmarks were built from entirely different data and agree:

| Benchmark | Basin-215M nMASE | Next best nMASE | Lead | Basin-215M nCRPS | Next best nCRPS | Lead |
|---|---:|---|---:|---:|---|---:|
| NASA prognostics (14 datasets) | **0.7128** | Chronos-3-base (473M) 0.7259 | 1.8% | **0.6330** | Chronos-3-base (473M) 0.6385 | 0.9% |
| Operational sensors (16 datasets) | **0.5425** | Timestral-209M 0.5493 | 1.2% | **0.4631** | Timestral-209M 0.4670 | 0.8% |

On both benchmarks, Basin-215M is first on nMASE and first on nCRPS ahead of every medium- and large-class peer.
Because part of every sensor's movement is irreducible noise, the true floor of achievable nMASE lies well above
zero — meaning a 1.2–3.6% reduction in raw nMASE corresponds to a noticeably larger share of the avoidable
forecast error.

### Per dataset

**nMASE:**

| Group | Dataset | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | 0.9958 | 1.0669 | 1.1412 | **0.9794** | 1.0163 | 1.0542 | 1.0068 | 1.0754 | 1.0221 | 1.1495 | Timestral-209M |
| Machining | emco_turning | 40 | 0.7505 | 0.7150 | 0.7279 | 0.7156 | 0.7546 | 0.7621 | 0.7400 | **0.7065** | 0.8449 | 0.9141 | TimeH2O-v1 |
| Machining | reamed_bores | 400 | **0.4851** | 0.5039 | 0.4968 | 0.4865 | 0.5097 | 0.4931 | 0.5042 | 0.5214 | 0.9231 | 0.7578 | Basin-215M |
| Machining | skf_grinder | 400 | **0.5007** | 0.5667 | 0.5236 | 0.5247 | 0.5168 | 0.5634 | 0.5203 | 0.5365 | 1.2228 | 0.7913 | Basin-215M |
| Machining | qit_ti_milling | 400 | 0.6623 | **0.6558** | 0.6782 | 0.6900 | 0.6833 | 0.7077 | 0.7099 | 0.7123 | 1.1482 | 0.9379 | Chronos-3-base |
| Motors | kit_gas_turbine | 82 | 0.4181 | 0.4075 | 0.3777 | **0.3709** | 0.4023 | 0.4070 | 0.3925 | 0.4122 | 0.6339 | 0.9265 | Timestral-209M |
| Motors | cira_pumps | 62 | **0.7630** | 0.7807 | 0.7746 | 0.8118 | 0.8295 | 0.7912 | 0.8344 | 0.9176 | 0.8499 | 0.8993 | Basin-215M |
| Motors | kaplan_hydro | 67 | 0.9782 | 0.9631 | 0.9760 | 1.0060 | 0.9881 | **0.9614** | 0.9793 | 1.0367 | 1.0174 | 1.0700 | TSFM-1-224M |
| Motors | kassel_motor_bench | 365 | **0.9691** | 0.9754 | 0.9734 | 0.9833 | 0.9921 | 0.9751 | 0.9828 | 0.9826 | 1.0053 | 1.0083 | Basin-215M |
| Motors | planetary_gearbox | 361 | 0.6550 | 0.6598 | 0.6626 | **0.6378** | 0.6394 | 0.6565 | 0.6394 | 0.6505 | 0.8946 | 0.8973 | Timestral-209M |
| Motors | rotor_bar_fatigue | 400 | 0.0311 | 0.0361 | 0.0470 | 0.0415 | 0.0529 | 0.0406 | 0.0570 | **0.0265** | 0.9092 | 0.4676 | TimeH2O-v1 |
| Motors | reprise_actuator | 400 | 0.4855 | 0.4812 | 0.4937 | 0.4650 | 0.4790 | 0.4818 | 0.5103 | **0.4640** | 1.3754 | 1.0046 | TimeH2O-v1 |
| Batteries, buildings | ebike_pack | 97 | 0.3671 | 0.3924 | 0.4151 | **0.3646** | 0.4141 | 0.4026 | 0.4198 | 0.4624 | 0.5968 | 0.6262 | Timestral-209M |
| Batteries, buildings | rise_second_life | 400 | **0.8405** | 0.8994 | 0.8859 | 0.8721 | 0.9187 | 0.9238 | 0.9524 | 0.8882 | 1.0460 | 1.0196 | Basin-215M |
| Batteries, buildings | rwth_home_storage | 400 | 0.6619 | 0.6555 | **0.6238** | 0.6448 | 0.6587 | 0.6731 | 0.6629 | 0.6784 | 0.7216 | 0.9886 | Chronos-3-small |
| Batteries, buildings | lbnl_building59 | 400 | 0.7667 | 0.7186 | **0.7043** | 0.7410 | 0.7528 | 0.8192 | 0.7592 | 0.7377 | 0.8288 | 0.9458 | Chronos-3-small |
| | **Overall (geometric mean)** | **4,330** | **0.5425** | 0.5551 | 0.5628 | 0.5493 | 0.5738 | 0.5704 | 0.5799 | 0.5608 | 0.9187 | 0.8818 | **Basin-215M** |

**nCRPS:**

| Group | Dataset | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Machining | sanji_spindle | 56 | 0.9486 | 0.9866 | 1.0267 | **0.9235** | 0.9440 | 0.9785 | 0.9362 | 0.9797 | 1.0976 | 1.1083 | Timestral-209M |
| Machining | emco_turning | 40 | 0.6701 | 0.6257 | 0.6408 | 0.6285 | 0.6679 | 0.6804 | 0.6551 | **0.6152** | 0.9875 | 1.1685 | TimeH2O-v1 |
| Machining | reamed_bores | 400 | **0.4008** | 0.4158 | 0.4095 | 0.4024 | 0.4193 | 0.4063 | 0.4146 | 0.4267 | 0.8466 | 1.0706 | Basin-215M |
| Machining | skf_grinder | 400 | **0.4120** | 0.4359 | 0.4150 | 0.4178 | 0.4274 | 0.4645 | 0.4305 | 0.4252 | 1.0238 | 0.7316 | Basin-215M |
| Machining | qit_ti_milling | 400 | 0.5387 | **0.5376** | 0.5506 | 0.5589 | 0.5578 | 0.5878 | 0.5608 | 0.5762 | 1.0538 | 0.9494 | Chronos-3-base |
| Motors | kit_gas_turbine | 82 | 0.3224 | 0.3134 | 0.3091 | **0.2954** | 0.3159 | 0.3141 | 0.3109 | 0.3275 | 0.5315 | 0.7402 | Timestral-209M |
| Motors | cira_pumps | 62 | **0.6420** | 0.6821 | 0.6424 | 0.6849 | 0.6907 | 0.6744 | 0.6942 | 0.7515 | 0.7247 | 0.7593 | Basin-215M |
| Motors | kaplan_hydro | 67 | 0.8935 | **0.8768** | 0.8861 | 0.9033 | 0.8963 | 0.8863 | 0.8946 | 0.9284 | 1.0826 | 1.0723 | Chronos-3-base |
| Motors | kassel_motor_bench | 365 | **0.9440** | 0.9473 | 0.9493 | 0.9546 | 0.9642 | 0.9533 | 0.9567 | 0.9569 | 0.9980 | 0.9800 | Basin-215M |
| Motors | planetary_gearbox | 361 | 0.5270 | 0.5349 | 0.5379 | **0.5164** | 0.5185 | 0.5317 | 0.5186 | 0.5285 | 0.8182 | 0.7985 | Timestral-209M |
| Motors | rotor_bar_fatigue | 400 | 0.0263 | 0.0318 | 0.0400 | 0.0335 | 0.0544 | 0.0340 | 0.0532 | **0.0221** | 0.7336 | 0.9872 | TimeH2O-v1 |
| Motors | reprise_actuator | 400 | 0.4157 | 0.4098 | 0.4475 | 0.4050 | 0.4230 | 0.4184 | 0.4317 | **0.4010** | 1.2436 | 0.9404 | TimeH2O-v1 |
| Batteries, buildings | ebike_pack | 97 | 0.3012 | 0.3504 | 0.3817 | **0.2973** | 0.3420 | 0.3199 | 0.3425 | 0.3762 | 0.5000 | 0.5457 | Timestral-209M |
| Batteries, buildings | rise_second_life | 400 | **0.7668** | 0.8132 | 0.8111 | 0.7966 | 0.8308 | 0.8561 | 0.8511 | 0.8048 | 0.9596 | 0.9609 | Basin-215M |
| Batteries, buildings | rwth_home_storage | 400 | 0.5514 | 0.8568 | 1.1857 | **0.5413** | 0.5425 | 0.5777 | 0.5497 | 0.5736 | 0.6661 | 0.9237 | Timestral-209M |
| Batteries, buildings | lbnl_building59 | 400 | 0.6183 | 0.5911 | **0.5802** | 0.6001 | 0.6165 | 0.6768 | 0.6148 | 0.5968 | 0.7034 | 0.8349 | Chronos-3-small |
| | **Overall (geometric mean)** | **4,330** | **0.4631** | 0.4891 | 0.5102 | 0.4670 | 0.4961 | 0.4891 | 0.4957 | 0.4749 | 0.8462 | 0.8953 | **Basin-215M** |

Where Basin-215M leads: `rise_second_life` (3.6% below Timestral-209M and 6.5% below Chronos-3-base),
`skf_grinder` (3.1% below Simons-178M and 4.6% below Timestral-209M), `cira_pumps` (1.5% below Chronos-3-small),
`kassel_motor_bench` and `reamed_bores` — winning both nMASE and nCRPS on all five. Where it trails:
`lbnl_building59` and `rwth_home_storage` (multi-day diurnal building/home-storage series where Chronos-3-small
leads) and `kit_gas_turbine` / `emco_turning`.

---

## 3. Validation set (15 sources, 3,991 cases)

Fifteen public, permissively licensed recordings (CC BY 4.0) that Basin-215M never trained or distilled on
(`val_add_v5`). Cases are drawn the same way as NASA cases: history lengths from 64 to 2,048 points, a 112-point
forecast, up to five covariates, history only.

The fifteen sources fall into two groups that play different roles (described in full in
[BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md#3-validation-set-15-sources-3991-cases)):

- **Group A — cyber-physical sensor measurements (8 sources):** `icnc_milling`, `machine_tool_heating`,
  `orc_turbogenerator`, `redox_flow`, `screw_driving`, `steel_fatigue_dfos`, `supercap_discharge`, `xjtu_sy_bearing`.
  These represent the bulk of operational machinery and degradation telemetry Basin is built for.
- **Group B — targeted stress patterns (7 sources):** `alfa`, `cmu_m100`, `cmu_vtol`, `gan_dpt_s50`, `kios_m300`,
  `kios_m300_vo`, `surge_transistors`. Fast-moving, rough signals whose jumps coincide with jumps in a covariate.

### Overall

| Model | Class | nMASE, all 15 | nCRPS, all 15 | nMASE, Group A (8) | nCRPS, Group A (8) | nMASE, Group B (7) | nCRPS, Group B (7) | Sources won (nMASE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Basin-215M** | Medium | **0.5419** | **0.4708** | **0.3608** | **0.3033** | **0.8625** | 0.7782 | **5 of 15 (3 of 8 in A, 2 of 7 in B)** |
| Chronos-3-small | Medium | 0.5728 | 0.5198 | 0.3968 | 0.3663 | 0.8712 | **0.7756** | 2 of 15 (0 of 8 in A, 2 of 7 in B) |
| Timestral-209M | Medium | 0.5754 | 0.4954 | 0.3974 | 0.3310 | 0.8784 | 0.7853 | 3 of 15 (2 of 8 in A, 1 of 7 in B) |
| Simons-297M | Large | 0.5785 | 0.5018 | 0.3925 | 0.3295 | 0.9012 | 0.8114 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| Simons-178M | Medium | 0.5799 | 0.5032 | 0.3956 | 0.3317 | 0.8979 | 0.8104 | 1 of 15 (1 of 8 in A, 0 of 7 in B) |
| Chronos-3-base | Large | 0.5848 | 0.5327 | 0.4128 | 0.3827 | 0.8707 | 0.7776 | 2 of 15 (0 of 8 in A, 2 of 7 in B) |
| TimeH2O-v1 | Medium | 0.5921 | 0.5131 | 0.4096 | 0.3446 | 0.9021 | 0.8088 | 2 of 15 (2 of 8 in A, 0 of 7 in B) |
| TSFM-1-224M | Medium | 0.6168 | 0.5422 | 0.4439 | 0.3787 | 0.8985 | 0.8171 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| Holt-Winters | Classical | 0.7973 | 0.7243 | 0.6201 | 0.5296 | 1.0625 | 1.0359 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |
| AutoTheta | Classical | 0.9123 | 0.8452 | 0.7800 | 0.7111 | 1.0912 | 1.0298 | 0 of 15 (0 of 8 in A, 0 of 7 in B) |

- **All 15 sources:** Basin-215M's nMASE is **5.4% lower** than Chronos-3-small's, **5.8% lower** than
  Timestral-209M's and **7.3% lower** than Chronos-3-base's (473M); its nCRPS is **5.0% lower** than
  Timestral-209M's and **11.6% lower** than Chronos-3-base's.
- **Group A:** nMASE **8.1% lower** than Simons-297M and **9.1% lower** than Chronos-3-small; nCRPS **8.0% lower**
  than Simons-297M and **8.4% lower** than Timestral-209M.
- **Group B:** unlike Basin-Tiny (which sat level with its tiny peers on Group B), Basin-215M beats **every
  medium- and large-class model on Group B nMASE** (0.8625 against Chronos-3-base 0.8707, Chronos-3-small 0.8712
  and Timestral-209M 0.8784) and is within 0.0026 of the best Group B nCRPS.

### Per source

**nMASE:**

| Group | Source | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | **0.4744** | 0.5210 | 0.5101 | 0.5384 | 0.5405 | 0.5911 | 0.5381 | 0.4788 | 0.8468 | 0.9393 | Basin-215M |
| A | machine_tool_heating | 105 | **0.5990** | 0.6568 | 0.6166 | 0.6254 | 0.6302 | 0.6489 | 0.6292 | 0.7363 | 0.7300 | 0.8015 | Basin-215M |
| A | orc_turbogenerator | 49 | 0.7662 | 0.7392 | 0.7532 | **0.7144** | 0.7315 | 0.7405 | 0.7599 | 0.8154 | 0.8011 | 0.9409 | Timestral-209M |
| A | redox_flow | 300 | 0.4251 | 0.5416 | 0.6394 | 0.5692 | 0.6264 | 0.9530 | 0.6125 | **0.4201** | 0.8938 | 0.8482 | TimeH2O-v1 |
| A | screw_driving | 300 | 0.2959 | 0.3592 | 0.3372 | 0.2887 | 0.2869 | 0.3556 | 0.2849 | **0.2797** | 0.3733 | 0.5263 | TimeH2O-v1 |
| A | steel_fatigue_dfos | 33 | 0.4527 | 0.5775 | 0.4913 | 0.5319 | **0.4153** | 0.4680 | 0.4256 | 0.5465 | 0.6451 | 0.7713 | Simons-178M |
| A | supercap_discharge | 284 | **0.0312** | 0.0402 | 0.0333 | 0.0409 | 0.0438 | 0.0446 | 0.0399 | 0.0578 | 0.1914 | 0.6100 | Basin-215M |
| A | xjtu_sy_bearing | 275 | 0.7431 | 0.7384 | 0.7360 | **0.7233** | 0.7367 | 0.7495 | 0.7379 | 0.7433 | 1.0718 | 0.9212 | Timestral-209M |
| B | alfa | 933 | 0.8813 | 0.8740 | 0.8826 | **0.8663** | 0.9095 | 0.9012 | 0.9054 | 0.9095 | 1.1695 | 1.1245 | Timestral-209M |
| B | cmu_m100 | 265 | 0.9640 | 0.9553 | **0.9504** | 0.9892 | 0.9959 | 1.0047 | 1.0004 | 1.0145 | 1.0806 | 1.2006 | Chronos-3-small |
| B | cmu_vtol | 184 | 0.7486 | **0.7477** | 0.7487 | 0.7801 | 0.7613 | 0.8023 | 0.7807 | 0.8079 | 0.9088 | 1.0673 | Chronos-3-base |
| B | gan_dpt_s50 | 300 | **0.8535** | 0.9286 | 0.9204 | 0.8559 | 0.9228 | 0.8836 | 0.9366 | 0.9647 | 1.4104 | 1.0359 | Basin-215M |
| B | kios_m300 | 232 | 0.9793 | **0.9740** | 0.9740 | 0.9765 | 0.9770 | 0.9853 | 0.9789 | 0.9809 | 1.0162 | 1.0091 | Chronos-3-base |
| B | kios_m300_vo | 131 | 0.8330 | 0.8023 | **0.7999** | 0.8869 | 0.8734 | 0.9109 | 0.8684 | 0.8343 | 0.9322 | 1.1473 | Chronos-3-small |
| B | surge_transistors | 300 | **0.8015** | 0.8375 | 0.8455 | 0.8145 | 0.8665 | 0.8203 | 0.8576 | 0.8260 | 0.9963 | 1.0656 | Basin-215M |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.5419** | 0.5848 | 0.5728 | 0.5754 | 0.5799 | 0.6168 | 0.5785 | 0.5921 | 0.7973 | 0.9123 | **Basin-215M** |

**nCRPS:**

| Group | Source | Cases | Basin-215M | Chronos-3-base | Chronos-3-small | Timestral-209M | Simons-178M | TSFM-1-224M | Simons-297M | TimeH2O-v1 | Holt-Winters | AutoTheta | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | icnc_milling | 300 | 0.3753 | 0.3989 | 0.3919 | 0.4165 | 0.4222 | 0.4855 | 0.4243 | **0.3749** | 0.6702 | 0.8458 | TimeH2O-v1 |
| A | machine_tool_heating | 105 | **0.4959** | 0.5279 | 0.5141 | 0.5115 | 0.5104 | 0.5445 | 0.5160 | 0.5971 | 0.6190 | 0.7002 | Basin-215M |
| A | orc_turbogenerator | 49 | 0.6570 | 0.6436 | 0.6604 | **0.6377** | 0.6405 | 0.6610 | 0.6510 | 0.6841 | 0.6721 | 0.8576 | Timestral-209M |
| A | redox_flow | 300 | **0.3275** | 0.4585 | 0.5342 | 0.4591 | 0.4852 | 0.8069 | 0.4790 | 0.3412 | 0.7211 | 0.7224 | Basin-215M |
| A | screw_driving | 300 | 0.2639 | 0.3364 | 0.3107 | 0.2612 | 0.2631 | 0.3128 | 0.2650 | **0.2559** | 0.3210 | 0.4849 | TimeH2O-v1 |
| A | steel_fatigue_dfos | 33 | 0.3923 | 0.4685 | 0.4101 | 0.4339 | **0.3614** | 0.4030 | 0.3721 | 0.4406 | 0.5498 | 0.6414 | Simons-178M |
| A | supercap_discharge | 284 | **0.0280** | 0.0766 | 0.0586 | 0.0341 | 0.0374 | 0.0379 | 0.0335 | 0.0545 | 0.1637 | 0.6121 | Basin-215M |
| A | xjtu_sy_bearing | 275 | 0.6158 | 0.6130 | 0.6109 | **0.5986** | 0.6152 | 0.6279 | 0.6167 | 0.6190 | 1.0646 | 0.9359 | Timestral-209M |
| B | alfa | 933 | 0.7428 | 0.7306 | 0.7353 | **0.7277** | 0.7653 | 0.7688 | 0.7611 | 0.7658 | 0.9762 | 1.0168 | Timestral-209M |
| B | cmu_m100 | 265 | 0.8431 | **0.8346** | 0.8430 | 0.8671 | 0.8778 | 0.8882 | 0.8795 | 0.8816 | 1.0810 | 1.1115 | Chronos-3-base |
| B | cmu_vtol | 184 | 0.6231 | **0.6146** | 0.6159 | 0.6408 | 0.6376 | 0.6579 | 0.6536 | 0.6691 | 0.8534 | 0.9605 | Chronos-3-base |
| B | gan_dpt_s50 | 300 | 0.8456 | 0.8903 | 0.8875 | **0.8410** | 0.8853 | 0.8634 | 0.8931 | 0.9246 | 1.5160 | 1.0123 | Timestral-209M |
| B | kios_m300 | 232 | 0.9647 | 0.9597 | **0.9587** | 0.9599 | 0.9610 | 0.9738 | 0.9620 | 0.9671 | 1.0102 | 1.0078 | Chronos-3-small |
| B | kios_m300_vo | 131 | 0.6943 | 0.6664 | **0.6480** | 0.7168 | 0.7580 | 0.8086 | 0.7430 | 0.7128 | 0.9169 | 1.0506 | Chronos-3-small |
| B | surge_transistors | 300 | **0.7820** | 0.8054 | 0.8021 | 0.7870 | 0.8311 | 0.7962 | 0.8289 | 0.7861 | 1.0123 | 1.0559 | Basin-215M |
| | **Overall, all 15 (geometric mean)** | **3,991** | **0.4708** | 0.5327 | 0.5198 | 0.4954 | 0.5032 | 0.5422 | 0.5018 | 0.5131 | 0.7243 | 0.8452 | **Basin-215M** |

---

## 4. What this means

- On the strictly held-out **NASA prognostics benchmark**, Basin-215M (`214.7M`) has the lowest overall nMASE
  (`0.7128`) and nCRPS (`0.6330`) of all ten models and wins the most datasets (`5 of 14` overall; `6 of 14` within
  the medium class). It beats **Chronos-3-base** (`473M`, `2.2×` larger) by 1.8% on nMASE and 0.9% on nCRPS, and
  beats every same-class (`100–250M`) peer by 2.7–7.8% on nMASE.
- On the strictly held-out **operational sensor benchmark** (16 independent datasets), Basin-215M is again first on
  both nMASE (`0.5425`) and nCRPS (`0.4631`) and wins the most datasets (`5 of 16` overall; `6 of 16` in the medium
  class), ahead of Timestral-209M (`0.5493 / 0.4670`), Chronos-3-base (`0.5551 / 0.4891`) and Chronos-3-small
  (`0.5628 / 0.5102`).
- **Covariates actively help on every benchmark:** masking covariates degrades Basin-215M from `0.7128 → 0.7234` on
  NASA (`+1.5%` error, driven by `-0.118` gain on `igbt_aging` and `-0.025` on `capacitor_stress`), from
  `0.5425 → 0.5449` on the operational sensor benchmark, and from `0.5419 → 0.5558` on `val_add_v5` (`+2.6%`).
- **Single-pass speed without custom kernels:** running natively in plain PyTorch (`up128=False`), Basin-215M takes
  a median of **30.0 ms** per forecast on an RTX 5070 (float32) and **339.5 ms** on a 6-thread desktop CPU.

## 5. Reproducing

| What | Where |
|---|---|
| Checkpoint (local) | `results/basin_220m/basin_215m_v9_grand/best_head.pt` (`859.0 MB`, SHA-256 `67cbea968a5f3e22baba874943a6869de53dfb92b6fecb425d6a654c7a79b41a`) |
| Cloud copy (Azure) | Azure container `checkpoints`, blob `results/basin_215m/basin_215m_v9_grand/best_head.pt` (identical SHA-256) |
| Model & evaluation code | `src/18_basin_220m/model_220m.py`, `src/18_basin_220m/eval_220m_full.py` (`--no-up128`) |
| Run NASA evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt results/basin_220m/basin_215m_v9_grand/best_head.pt --bench nasa --no-up128` |
| Run operational sensor evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt results/basin_220m/basin_215m_v9_grand/best_head.pt --bench ops --no-up128` |
| Run validation evaluation | `python src/18_basin_220m/eval_220m_full.py --ckpt results/basin_220m/basin_215m_v9_grand/best_head.pt --bench val5 --no-up128` |
| Saved Basin-215M scores & forecasts | `results/basin_220m/basin_215m_v9_grand/eval_suite/best_head_native_{nasa,ops,val5}.json` |
| Comparison model scores | `results/basin_220m/benchmark_cache/all_tiers_benchmark_summary.json`, `results/basin_next/nasa_latency/{new4,ops,val4,val5alfa}_summary.json` |
| Training pipeline & full development log | `src/18_basin_220m/run_v9_grand.sh`, [BASIN_215M_PLAN.md](../model_training/BASIN_215M_PLAN.md) |
