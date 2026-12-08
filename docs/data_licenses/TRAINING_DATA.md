# What Basin is trained on

One list of all data that goes into the model, for anyone who wants to know.
The licence of each real dataset is explained in [README.md](README.md); the
credit lines are in [ATTRIBUTIONS.md](ATTRIBUTIONS.md).

State: 2026-12-08.

## The two phases

| Phase | Data | Real recordings? |
|---|---|---|
| Pre-training (two rounds of three passes) | tables made by the project's own generators (`src/01_data_generation`) | no recorded series; see below |
| Annealing (four passes, planned) | the collection `real_v5`: pieces cut from the public datasets below (recipe `configs/annealing/real_data_only.json`) | only real recordings |

The generators are programs of this project, but they are not blind to
real data:

- Their settings were chosen by comparing their output with real datasets
  (see `docs/dataset_similarity` and `docs/data_generation`).
- Two patterns of the current generator (`empirical_profile` and
  `seasonal_meter`) draw new series from statistical descriptions of real
  records: the shape of the repeating cycle, the spectrum, the distribution
  of the values. The descriptions are in parameter files built from the
  earlier collection `real_v4` (`src/13_dataset_similarity/empirical_bank.py`).
  No series is stored in them, but a generated series of these patterns
  follows one real record closely in its statistics.
- The file used on 2026-12-07 describes records of these sources: Mesa
  del Sol, 3W, Electricity, the hydraulic rig, NEATS, MetroPT-3, tablet
  compression, Kelmarsh, Solar, NCM+NCA battery cycling, Tennessee Eastman,
  the boiler, lithium-ion battery cycle life, the caster, the triaxial
  bearing, the CNC mill, BATADAL and PRONTO.

## Never trained on

- **NASA's prognostics data** (the benchmark of stage 14, fourteen datasets),
  in any copy, also not the copies on Kaggle.
- **FakeBench-TS** (stage 9) and the holdout tables of stage 6, which come
  from the generators but are kept apart from the training tables.
- **CATS and the UCR anomaly archive** (stage 11).

Three things that were benchmarks are training data now, so results on them
no longer say anything about unseen data once the model is annealed: the
**IND-Eval** windows (stage 12), the **Micromill caster** (stage 11) and the
**hydraulic test rig**.

## Real datasets in `real_v5`

All are recordings over time of machines, plants, vehicles, batteries,
buildings or spacecraft. Four were simulated by their publishers and are
marked so. Every licence allows publishing a trained model under a
permissive licence; data under share-alike, no-derivatives or non-commercial
terms, or without a stated licence, is not taken.

"Tables" is the number of training tables cut from the dataset in the
collection of 2026-12-07 (71,999 tables in all, from 57 sources).

### Machines and test benches

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| MetroPT-3, air compressor of a metro train | `metropt3` | UCI 791 | CC BY 4.0 | 1,761 |
| MetroPT2, air compressor of a metro train | `metropt2` | Zenodo 7766691 | CC BY 4.0 | 1,804 |
| Hydraulic test rig | `hydraulic` | UCI 447 | CC BY 4.0 | 1,693 |
| Marine diesel engine on a test bench | `marine_engine` | Zenodo 19857425 | CC BY 4.0 | 931 |
| Car engine (OBD-II), 100 hours of driving | `obd_driving` | Kaggle, "Pedro" | CC BY 4.0 | 856 |
| Fuel cell air system, endurance run | `fuel_cell_air_system` | Zenodo 3554978 | CC BY 4.0 | 2,875 |
| Filter clogging, run to failure | `filter_clogging` | Kaggle, Prognostics @ HSE | CC BY 4.0 | 104 |
| Refinery compressor | `refinery_compressor` | Zenodo 14866092 | CC BY 4.0 | 116 |
| Gas turbine of a power plant | `gas_turbine` | UCI 551 | CC BY 4.0 | 54 |
| Splitting saw | `splitting_saw` | Zenodo 6337356 | CC BY 4.0 | 49 |
| Gas sensor array | `gas_sensor_array` | UCI 322 | CC BY 4.0 | 173 |
| Paper insulation under high voltage | `insulation_discharge` | Zenodo 23426113 | CC BY 4.0 | 639 |
| Composite pressure vessels, fatigue tests | `composite_vessel` | Zenodo 20035410 | CC BY 4.0 | 2,281 |

### Bearings and machining

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| KAIST bearing, run to failure | `kaist_bearing` | Mendeley 5hcdd3tdvb (copy on Kaggle) | CC BY 4.0 | 2,233 |
| PoliTO bearing endurance test | `polito_bearing` | Zenodo 3559553 | CC BY 4.0 | 448 |
| Triaxial bearing vibration | `triaxial_bearing` | Mendeley, Kumar et al. (copy on Kaggle) | CC BY 4.0 | 136 |
| Rolling mill bearing | `rolling_mill` | Kaggle, L. Duss | CC0 | 236 |
| End-mill wear on a desktop CNC | `end_mill_wear` | Zenodo 21845441 | CC BY 4.0 | 2,438 |
| CNC mill tool wear (University of Michigan) | `milling` | Kaggle, S. Sun | CC0 | 160 |
| CNC turning | `cnc_turning` | Kaggle, CETIM | CC BY 4.0 | 277 |
| Arc welding | `arc_welding` | Zenodo 15497262 | CC BY 4.0 | 3,264 |
| Milling robot, vibration of the tool tip | `robot_milling` | Mendeley n7yrzhctrt | CC0 1.0 | 62 |

### Process plants

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Industrial boiler | `boiler` | Kaggle, N. Manaenkov | CC BY 4.0 | 315 |
| Iron ore flotation plant | `mining_flotation` | Kaggle, E. Magalhães Oliveira | CC0 | 642 |
| Ferrosilicon production, sieving machine | `ferrosilicon` | Zenodo 7745622 | CC BY 4.0 | 2,814 |
| Cryogenics plant of an accelerator | `cryogenics_plant` | Zenodo 10709066 | CC BY 4.0 | 1,995 |
| Micromill continuous caster | `caster` | Carnegie Mellon University, KiltHub | CC BY 4.0 | 186 |
| Steel works energy use | `steel_energy` | UCI 851 | CC BY 4.0 | 18 |
| Tablet compression | `tablet_compression` | figshare, through IND-Eval | CC BY 4.0 | 1,383 |
| 3W oil wells | `3w` | Petrobras, through IND-Eval | CC BY 4.0 | 3,950 |
| NEATS drilling | `neats` | Australian regulator, through IND-Eval | CC BY 4.0 | 2,261 |
| PRONTO multiphase flow | `pronto` | Zenodo, through IND-Eval | CC BY 4.0 | 48 |
| Tennessee Eastman process (**simulated**) | `tennessee_eastman` | Harvard Dataverse (copy on Kaggle) | public domain | 1,246 |
| BATADAL water network (**simulated**) | `batadal` | batadal.net | CC BY 4.0 | 68 |

### Energy, wind and buildings

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Kelmarsh wind farm | `kelmarsh` | Zenodo, Cubico | CC BY 4.0 | 931 |
| Penmanshiel wind farm | `penmanshiel` | Zenodo 16807304 | CC BY 4.0 | 3,371 |
| Aventa research wind turbine | `aventa_turbine` | Zenodo 15700928 | CC BY 4.0 | 1,895 |
| Wind turbine SCADA (CAICT) | `wind_turbine_scada` | Zenodo 13284787 | CC BY 4.0 | 644 |
| District heating substations (PreDist) | `district_heating` | Zenodo 19496480 | CC BY 4.0 | 776 |
| Mesa del Sol microgrid | `mds` | Dryad, through IND-Eval | CC0 1.0 | 5,745 |
| Electricity, 370 meters | `electricity` | UCI 321, through IND-Eval | CC BY 4.0 | 4,055 |
| Solar plant output (**simulated**, NREL) | `solar` | NREL, through IND-Eval | US government work | 959 |
| Building Data Genome Project 2 | `building_meters` | Zenodo 3887306, release v1.0 | CC BY 4.0 | 3,218 |

### Batteries

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Lithium-ion battery cycle life (Toyota Research Institute data) | `battery` | Kaggle, "Solitary Seeker" | CC BY 4.0 | 296 |
| NCM+NCA battery cycling | `battery_cycling` | Zenodo 6405084 | CC BY 4.0 | 744 |
| Battery drive cycles (Panasonic and LG cells) | `battery_drive_cycles` | Mendeley, P. Kollmeyer | CC BY 4.0 | 348 |
| BatteryLife: zinc-ion, sodium-ion, CALB and XJTU cells | `battery_zn_coin`, `battery_na_ion`, `battery_calb`, `battery_xjtu` | Zenodo 19688272 | CC BY 4.0 | 540, 261, 110, 94 |
| Battery cells and packs | `battery_packs` | Zenodo 20132842 | CC BY 4.0 | 3,228 |
| Grid battery storage | `grid_battery` | Zenodo 22947521 | CC BY 4.0 | 3,023 |
| NMC pouch cells | `nmc_pouch_cells` | Zenodo 19387650 | CC BY 4.0 | 1,988 |

### Spacecraft

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| SMAP satellite and Curiosity rover telemetry | `spacecraft_telemetry` | telemanom (NASA JPL), copy on Kaggle | BSD-style licence of the repository, with a doubt (see README.md) | 276 |
| ESA Anomaly Dataset, three satellites | `esa_missions` | Zenodo 15237121 | CC BY 3.0 IGO | 922 |
| OPSSAT-AD, OPS-SAT satellite | `ops_sat` | Zenodo 15108715 | MIT / CC BY 4.0 | 130 |
| Mars Express, heater power lines | `mars_express` | figshare 14350445 | CC0 | 929 |

The SMAP and Curiosity telemetry is not part of NASA's prognostics data.

## Read by the script but not in the collection

These are left out because of their licence, unless
`--restricted-licences` is given, which is not done for a model that is
published:

| Dataset | Licence |
|---|---|
| ETT (electricity transformer temperature) | CC BY-ND 4.0 |
| CWRU bearing data | CC BY-SA 4.0 (Kaggle copy) |
| Electric motor test bench (Paderborn) | CC BY-SA 4.0 |
| Production plant (inIT-OWL) | CC BY-SA 3.0 |

The earlier collections `real_v2` to `real_v4` contained ETT, and `real_v4`
the CWRU data.

## How the real data is changed

Pieces of 112 to 2,056 rows are cut from each recording, a fixed number per
dataset and evenly spread, so that no dataset gives more than a few thousand
tables. The channels of a piece are dealt into tables of one value to
predict and up to six others. Recordings on uneven clocks are put on an even
grid first. Labels (fault, anomaly, remaining life) are not read. The script
is `src/01_data_generation/real_data_tables.py`.
