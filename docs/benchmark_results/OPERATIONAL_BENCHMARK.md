# Operational sensor benchmark: results (16 datasets, 4,330 cases)

**Date:** 2026-12-20
**Models:** the seven models of [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md), run the same way:
- Basin-Tiny (`bn_v13_v11a_safeq_head`, 29.6M parameters)
- Timestral-28M
- Chronos-3 tiny
- TSFM-1-28M
- Simons-25M
- Holt-Winters
- AutoTheta

This is a second test of the models, independent of the NASA benchmark, on sixteen public recordings of machines
and energy systems. None of them is NASA data. Basin-Tiny was never trained or validated on any of them, and no
model or setting was chosen by these scores. The run settings were written down before any model ran, in
`results/model/operational_benchmark/PLAN.md`. How the data was chosen, converted and licensed:
[src/17_operational_benchmark/README.md](../../src/17_operational_benchmark/README.md). The summary of these
results is section 2 of [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md).

NASA remains the primary benchmark, because it is one coherent collection that we did not assemble. This benchmark
supports it on more data: no existing collection of operational datasets fitted, so we assembled one. We made one
final search on 2026-12-17, after Basin-Tiny had finished training and had been scored on NASA. We took the public
sensor datasets of cyber-physical machines we found without first looking at how any model does on them. The only
ones left out were outside that domain, could not be downloaded, or were not licensed CC BY 4.0 or CC0. The
benchmark was run once, and the results are reported as they came out.

## How the benchmark is built

- **Same pipeline as NASA.** Every case is drawn by the NASA benchmark's own code (stage 14), unchanged:
  - histories of 64 to 2,048 points and a 112-point forecast;
  - the target is a sensor that actually moves;
  - up to five other sensors of the same recording are covariates, history only;
  - at most 400 cases per dataset, shared fairly between the machines or units in it.
- **Covariates.** The five pretrained models get the covariates: Basin-Tiny, Timestral-28M, Chronos-3 tiny and
  TSFM-1-28M as past covariates, Simons-25M as extra variates (as on NASA). No model sees future covariate values.
  Holt-Winters and AutoTheta forecast the target alone.
- **Scores.** nMASE (median forecast, leading) and nCRPS (10%–90% quantiles), each divided by the naive forecast
  per dataset. The overall score is the geometric mean over the 16 datasets, so every dataset counts the same.
  Lower is better.
- **Bold** marks the best model of a row or column.
- **Datasets in the three groups:**
  - Machining (5): a milling spindle, CNC turning, reaming, a bearing ring grinder, an end mill in titanium.
  - Motors, pumps, turbines and drives (7): a micro gas turbine, centrifugal pumps, Kaplan turbines, a motor test
    bench, a planetary gearbox, a motor with a breaking rotor bar, an aircraft actuator.
  - Batteries and buildings (4): an e-bike pack, second-life storage, home storage systems, an office building.

## Overall

**nMASE** (median forecast):

| Model | Parameters | nMASE, all 16 | Machining (5) | Motors, pumps, turbines, drives (7) | Batteries and buildings (4) | Datasets won (nMASE) |
|---|---:|---:|---:|---:|---:|---:|
| **Basin-Tiny** | 29.6M | **0.5573** | **0.6633** | **0.4555** | 0.6378 | 4 of 16 |
| Timestral-28M | 28M | 0.5757 | 0.6857 | 0.4844 | **0.6257** | **6 of 16** |
| TSFM-1-28M | 26.9M | 0.5767 | 0.7006 | 0.4629 | 0.6645 | 3 of 16 |
| Chronos-3 tiny | 25M | 0.5860 | 0.7158 | 0.4830 | 0.6400 | 1 of 16 |
| Simons-25M | 25.1M | 0.5921 | 0.6896 | 0.4963 | 0.6665 | 2 of 16 |
| AutoTheta | – | 0.8818 | 0.9002 | 0.8705 | 0.8790 | 0 of 16 |
| Holt-Winters | – | 0.9187 | 1.0228 | 0.9332 | 0.7817 | 0 of 16 |

**nCRPS** (10%–90% quantiles):

| Model | Parameters | nCRPS, all 16 | Machining (5) | Motors, pumps, turbines, drives (7) | Batteries and buildings (4) |
|---|---:|---:|---:|---:|---:|
| **Basin-Tiny** | 29.6M | **0.4803** | **0.5793** | **0.3910** | 0.5447 |
| Timestral-28M | 28M | 0.4927 | 0.5795 | 0.4205 | **0.5306** |
| TSFM-1-28M | 26.9M | 0.4954 | 0.6000 | 0.4005 | 0.5657 |
| Simons-25M | 25.1M | 0.5079 | 0.5836 | 0.4350 | 0.5596 |
| Chronos-3 tiny | 25M | 0.5084 | 0.6060 | 0.4227 | 0.5638 |
| Holt-Winters | – | 0.8462 | 0.9980 | 0.8462 | 0.6885 |
| AutoTheta | – | 0.8953 | 0.9925 | 0.8887 | 0.7974 |

- **Overall:** Basin-Tiny has the best overall nMASE and nCRPS of the seven models. Its nMASE is 3.2% lower than
  Timestral-28M's, 3.4% lower than TSFM-1-28M's, 4.9% lower than Chronos-3 tiny's and 5.9% lower than Simons-25M's. Its nCRPS is
  2.5%, 3.0%, 5.5% and 5.4% lower than those four.
- **By group:** Basin-Tiny leads on machining and on motors, pumps and turbines. Timestral-28M leads on batteries and
  buildings, where Basin-Tiny is second on both scores (nMASE 1.9% behind, nCRPS 2.7% behind).
- **Datasets won:** Basin-Tiny is best on fewer single datasets than Timestral-28M (4 against 6). Its margins
  where it leads are larger than its deficits where it trails, so it comes out first overall.
- **Classical models:** Holt-Winters and AutoTheta beat the naive forecast overall, but are far behind every
  pretrained model and best on no dataset.

## Per dataset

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

**Where Basin-Tiny leads**

- **Bearing ring grinder (`skf_grinder`):** the clearest lead. Its nMASE is 6.5% below Simons-25M's and 11% below
  Timestral-28M's, and it is also best on nCRPS.
- **Reaming (`reamed_bores`) and the milling spindle (`sanji_spindle`):** smaller leads on nMASE, 1.5% and 2.1%.
- **Rotor bar (`rotor_bar_fatigue`):** 15% below TSFM-1-28M.

**Where it trails**

- **Batteries and the building:** Timestral-28M has the best median forecast on all four datasets. Basin-Tiny is
  0.4% to 2.9% behind on each.
- **Aircraft actuator (`reprise_actuator`):** 7% behind TSFM-1-28M.
- **Micro gas turbine (`kit_gas_turbine`):** 7–8% behind Simons-25M and Timestral-28M.

**Near the naive forecast**

- On the motor test bench (`kassel_motor_bench`), the Kaplan turbines (`kaplan_hydro`) and the milling spindle
  (`sanji_spindle`), every model is close to the naive forecast (0.96 to 1.08). On the test bench the pretrained models are
  within 1% of each other.

## Compared with the NASA benchmark and the validation set

| Benchmark | Basin-Tiny nMASE | Next best | Lead |
|---|---:|---|---:|
| NASA (14 datasets, strictly held out) | 0.7449 | Timestral-28M 0.7600 | 2.0% |
| This benchmark (16 datasets, strictly held out) | 0.5573 | Timestral-28M 0.5757 | 3.2% |
| Validation set, Group A (8 sources, used for development) | 0.3688 | Simons-25M 0.4053 | 9.0% |

- **The two held-out tests agree:** on both benchmarks Basin-Tiny is first on nMASE and on nCRPS, with an nMASE
  2–6% lower than each published model's.
- **The validation set's margin is larger:** Basin-Tiny's lead on validation Group A (9–21% over the published
  models) is larger than on either held-out benchmark. Group A was used to choose checkpoints and settings, so a
  larger margin there is to be expected.
- **Timestral-28M** is the strongest published model on both held-out benchmarks, and better than Basin-Tiny on
  batteries and the building.
- **What a 3.2% lead means:** nMASE compares with the naive forecast and does not show how low the error could
  go. If part of each signal is noise no model can forecast, the achievable nMASE lies well above zero, and a few
  percent closer to it is a large share of the avoidable error. See section 2 of
  [BASIN_TINY_BENCHMARK.md](BASIN_TINY_BENCHMARK.md).

## Median time of one forecast

The same machine and method as on NASA: RTX 5070, torch 2.12, one case per call, batch size 1. Only the
median time of one forecast is given here; it is in line with the NASA timings.

| Model | Median time of one forecast |
|---|---:|
| Basin-Tiny (plain PyTorch, bf16) | 20.4 ms |
| Timestral-28M | 31.7 ms |
| Chronos-3 tiny | 31.9 ms |
| TSFM-1-28M | 54.2 ms |
| Simons-25M | 13.8 ms |
| Holt-Winters (CPU) | 33.3 ms |
| AutoTheta (CPU) | 20.7 ms |

No model gave a non-finite value, and AutoTheta never fell back to the naive forecast.

## Limits

- **Six small datasets:** six datasets have 40 to 97 cases (`emco_turning`, `sanji_spindle`, `cira_pumps`,
  `kaplan_hydro`, `kit_gas_turbine`, `ebike_pack`). They count as much as the others in the geometric mean, so
  their scores are noisier.
- **Single units:** several datasets come from one machine (the reamer, the titanium end mill, the gearbox, the
  actuator, the motor bench), so their cases are related.
- **Partial downloads:** some large records were taken only in part, spread evenly over the record (the grinder,
  the titanium end mill, the gearbox, 4 of the 21 home storage systems). The README lists what was taken.
- **Assembled by us:** unlike NASA's collection, this set was put together by the project, so how the datasets
  were chosen cannot be checked from the outside. That is why NASA stays the primary benchmark.
- **Building 59 gap fills:** the authors filled gaps in their published files. The reader removes the fills it can
  recognise, but some may remain.

## Reproducing

| What | Where |
|---|---|
| Readers, conversion, case drawing | `src/17_operational_benchmark/` (README there) |
| Raw downloads | `data/05_benchmarks/OPS/<dataset>/` (on this machine a junction to `D:\Basin\ops_raw`) |
| Tables and cases | `data/05_benchmarks/OPS_processed/` (`catalog.json`, `cases.parquet`, `prepared.json` with its sha256) |
| Settings fixed before the run | `results/model/operational_benchmark/PLAN.md` |
| Model run | in WSL, with `HF_HUB_OFFLINE=1`: `python src/15_basin_tiny/nasa_latency.py --tag ops --cases data/05_benchmarks/OPS_processed --models basin_pytorch timestral_28m chronos3_tiny tsfm1_28m simons_25m holtwinters autotheta` |
| Forecasts, times, scores | `results/basin_next/nasa_latency/ops_<model>.npz`, `ops_summary.json` |
| Model revisions | Timestral-28M `49b26409`, Chronos-3 tiny `54f1ce6f` (the same weights as the NASA run's `2e83f149`), TSFM-1-28M and Simons-25M as in `SNAPSHOTS` of `nasa_latency.py` |
