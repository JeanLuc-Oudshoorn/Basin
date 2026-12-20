# What Basin is trained on

One list of all data that goes into the model, for anyone who wants to know.
The licence of each real dataset is explained in [README.md](README.md); the
credit lines are in [ATTRIBUTIONS.md](ATTRIBUTIONS.md).

State: 2026-12-16.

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
- **The validation sources of BasinNext** (README.md, "Validation sources
  of BasinNext, added on 2026-12-16"): `kios_m300`, `kios_m300_vo`,
  `cmu_vtol`, `cmu_m100`, `surge_transistors` and `gan_dpt_s50`, and the
  SNS converter pulses checked beside them. BasinNext also leaves out the
  eight sources of its validation set `val_add_v2` (see "BasinNext"
  below); the collections of the original Basin do contain them.
- **The operational sensor benchmark** (stage 17, added 2026-12-20; see
  README.md, "Operational sensor benchmark"): `sanji_spindle`,
  `emco_turning`, `reamed_bores`, `skf_grinder`, `qit_ti_milling`,
  `kit_gas_turbine`, `cira_pumps`, `kaplan_hydro`, `kassel_motor_bench`,
  `planetary_gearbox`, `rotor_bar_fatigue`, `reprise_actuator`,
  `ebike_pack`, `rise_second_life`, `rwth_home_storage` and
  `lbnl_building59`. They were found after Basin-Tiny's training and must
  stay out of every training collection and validation set.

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

## Real datasets in the later collections

Four collections were built after `real_v5`, each under its own name in
`data/01_real_tables` (none of them replaces another). Same rules as above.

### `real_new_v2` (2026-12-09, 2,576 tables)

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Five-axis CNC milling with changeovers (THWS) | `cnc_changeovers` | Zenodo 15735480 | CC BY 4.0 | 380 |
| Milling with varying tool wear (Leibniz University Hannover) | `hannover_milling` | Mendeley zpxs87bjt8 | CC BY 4.0 | 1,925 |
| Si IGBT under accelerated power cycling (UPC) | `igbt_power_cycling` | CORA, doi:10.34810/DATA3204 | CC BY 4.0 | 212 |
| Ball bearings run to failure (Paderborn University) | `paderborn_bearing` | Zenodo 10868257 | CC BY 4.0 | 59 |

### `real_add_v1` (2026-12-11, 4,272 tables)

Built for the development set (version 3 and 4) and the training trials
beside it.

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Li plating and SEI growth, 45 coin cells | `li_plating` | Mendeley m8w8sjk3vm | CC BY 4.0 | 626 |
| Samsung INR21700-50E ageing, project REBELION | `rebelion` | e-cienciaDatos, doi:10.21950/GT4LKX | CC BY 4.0 | 2,607 |
| SCA bearing dataset (pulp mill) | `sca_bearing` | Mendeley tdn96mkkpt | CC BY 4.0 | 21 |
| 280 Ah prismatic LFP cell, project TEMPEST | `tempest_lfp` | Zenodo 20813753 | CC BY 4.0 | 106 |
| UConn-ILCC NMC/Gr battery ageing | `uconn_nmc` | UConn Digital Commons, REIL Datasets 2 | CC BY 4.0 | 600 |
| Bearing database of the Polytechnic University of Madrid | `upm_bearing` | Zenodo 3898942 | CC BY 4.0 | 312 |

### `real_add_v2` (2026-12-13, 5,995 tables, at most five covariates)

Recordings of cyber-physical systems closest to the domains of the NASA
benchmark (milling, bearings, fatigue and cracks, capacitors, batteries, a
fuel cell stack, a turbofan), and some other machines. The raw downloads
were deleted after the build; see README.md, "Cyber-physical datasets,
added on 2026-12-13".

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Robot-built coin cells, AutoBASS | `autobass_coin` | Zenodo 7299473 | CC BY 4.0 | 327 |
| Lithium-ion cell ageing, 48 cells (Bayreuth) | `bayreuth_cells` | Zenodo 15755725 | CC BY 4.0 | 235 |
| Wind turbine blade in a fatigue test (ETH Zurich) | `blade_fatigue` | Zenodo 13692213 | CC BY 4.0 | 161 |
| DGEN 380 turbofan on a test bench (Safran Tech) | `dgen_turbofan` | Zenodo 13860307 | CC BY 4.0 | 283 |
| Axial ball bearings with spalls (DLR, Tekniker) | `dlr_axial_bearing` | Mendeley chwhh9n3bf | CC BY 4.0 | 168 |
| Engine main journal bearings in a climatic chamber | `engine_journal_bearing` | Mendeley 3fcrrdjjvk | CC BY 4.0 | 388 |
| Fatigue of composite laminates, acoustic emission (F-MOC, TU Delft) | `fmoc_composites` | Mendeley 4zm6jh8jkd | CC BY 4.0 | 126 |
| Lithium-ion cells under a forklift's load (Aalborg) | `forklift_battery` | Mendeley yz4pttm73n | CC BY 4.0 | 443 |
| Fuel cell stack, accelerated stress tests (FCLAB) | `fuel_cell_stack` | Mendeley dygg6swnpt | CC BY 4.0 | 278 |
| HUST bearings, faults of six kinds | `hust_bearing` | Mendeley cbv7jyx4p9 | CC BY 4.0 | 297 |
| LFP cells cycled to end of life, 77 cells (HUST) | `hust_lfp` | Mendeley nsc7hnsg4s | CC BY 4.0 | 500 |
| i-CNC milling vibration and chatter | `icnc_milling` | Zenodo 15308467 | CC BY 4.0 | 232 |
| Large machine tool warming up (UPV/EHU) | `machine_tool_heating` | Zenodo 16579804 | CC BY 4.0 | 40 |
| Milling forces and tool wear, tools T01-T03 | `milling_force_wear` | Mendeley tczdvdhtvh | CC BY 4.0 | 153 |
| 300 kW ORC turbogenerator (IMP PAN) | `orc_turbogenerator` | Zenodo 24497285 | CC BY 4.0 | 32 |
| Bearings at changing speed (University of Ottawa) | `ottawa_bearing` | Mendeley v43hmbwxpm | CC BY 4.0 | 240 |
| Zero-gap redox flow cells, 59 cells | `redox_flow` | Zenodo 21238174 | CC BY 4.0 | 220 |
| Milling cutters used until they failed (Rzeszów) | `rzeszow_milling` | figshare 28589216 | CC BY 4.0 | 343 |
| Industrial screw driving (TU Dortmund) | `screw_driving` | Zenodo 23853641 | CC BY 4.0 | 360 |
| Steel beams in fatigue, fibre-optic strain (TU Braunschweig) | `steel_fatigue_dfos` | Zenodo 23033202 | CC BY 4.0 | 15 |
| Supercapacitor discharge curves, 25 F and 50 F (Innsbruck) | `supercap_discharge` | Zenodo 19221698 | CC BY 4.0 | 96 |
| Synchronous generators with internal faults (São Paulo) | `synchronous_generators` | Zenodo 13685630 | CC BY 4.0 | 348 |
| Flexible supercapacitors over 10,000 cycles (Tampere) | `tampere_supercapacitor` | Zenodo 22106814 | CC BY 4.0 | 204 |
| Trochoidal milling forces and spindle power | `trochoidal_milling` | Zenodo 23688554 | CC BY 4.0 | 331 |
| XJTU-SY bearings, run to failure | `xjtu_sy_bearing` | Zenodo 24373802 | CC BY 4.0 | 175 |

### `real_add_v3` (2026-12-13, 1,443 tables, at most five covariates)

A second batch of the same evening: eight sets near NASA's domains (guided
waves and fatigue of composites and metal structures, a SiC power
converter, run-to-failure machines, bearings at varying speed) and four
battery sets, kept to about 150 tables each so that batteries do not
dominate the real data. The raw downloads were deleted after the build;
see README.md, "Second batch, added on 2026-12-13".

| Dataset | Name in the collection | From | Licence | Tables |
|---|---|---|---|---|
| Guided waves through a wind turbine blade in fatigue (ETH Zurich) | `blade_guided_waves` | Zenodo 13692213 | CC BY 4.0 | 91 |
| Lamb waves in a CFRP plate from -50 to 50 °C | `cfrp_lamb_waves` | Zenodo 7018859 | CC BY 4.0 | 162 |
| CFRP tubes in multiaxial fatigue | `cfrp_tube_fatigue` | Zenodo 17963959 | CC0 | 155 |
| 3D-printed robotic grippers run to failure (University of Porto) | `gripper_wear` | Zenodo 23900128 | CC BY 4.0 | 131 |
| ISU-ILCC lithium-polymer cell ageing, reference tests | `isu_ilcc_cells` | figshare 22582234 | CC BY 4.0 | 125 |
| KAIST bearings at varying speed: vibration, current, speed | `kaist_varying_speed` | Mendeley j8d8pfkvj2 | CC BY 4.0 | 119 |
| Large-format LFP storage cells, check-ups (Offenburg) | `offenburg_lfp` | Zenodo 22939281 | CC BY 4.0 | 59 |
| Panasonic NCR18650B cells under car load profiles | `panasonic_ev_cells` | Zenodo 7896429 | CC BY 4.0 | 110 |
| Retired cells in a second life (Shandong University) | `second_life_cells` | Zenodo 14859405 | CC BY 4.0 | 159 |
| 3.3 kV SiC MOSFET traction converter test rig | `sic_traction_converter` | Zenodo 20395811 | CC BY 4.0 | 32 |
| Guided waves through a water tank, 2012-2020 | `water_tank_waves` | Zenodo 18879904 | CC BY 4.0 | 190 |
| Electromechanical cylinder on the ZeMA test bed | `zema_cylinder` | Zenodo 5185953 | CC BY 4.0 | 110 |


## BasinNext (`src/15_basin_tiny`)

BasinNext is a second, smaller model (under 30 million parameters) trained by
its own scripts (`src/15_basin_tiny/train_v9.py` and the variants beside it),
not by the pre-training and annealing above. Each training example comes
from one of these streams, in shares set per run:

| Stream | What | Real recordings? |
|---|---|---|
| Real tables | `neon_real_v3_final` (in WSL `~/.cache/basin/neon_real_v3_final`): 65,374 tables of 92 sources, taken from the collections `real_v5`, `real_new_v2`, `real_add_v1`, `real_add_v2` and `real_add_v3` above and filtered by the 56 NASA-likeness descriptors (`experiments/neon/pack_and_merge_real_add_v3.py`); some are mixed with each other or with KernelSynth series (TSMixup) | yes |
| SCM tables | 60,000 tables packed from the processed tables of Basin's own pre-training corpus (`data/02_processed/two_corpora`, `src/15_basin_tiny/pack_scm_from_shards.py`), so what "The two phases" says about the generators applies here too | no |
| Coupled KernelSynth | Gaussian-process series whose channels share components (`src/15_basin_tiny/kernelsynth.py`), made during training | no |
| Coupled physics | hand-built coupled channels: simple dynamic systems, repeating test protocols, degradation ramps (`src/15_basin_tiny/synth_coupled.py`), made during training | no |
| Shared jitter, periodic switching | hand-built generators (`src/15_basin_tiny/synth_jitter.py`, `synth_switching.py`, 2026-12-16), not fitted to any data; used only in the trial runs `bn_v910_p32_jitter` and `bn_v911_p32_switch` | no |

Sources of the collections above that BasinNext does not train on:

- the eight sources of its validation set `val_add_v2`, kept apart for
  validation: `icnc_milling`, `machine_tool_heating`, `orc_turbogenerator`,
  `redox_flow`, `screw_driving`, `steel_fatigue_dfos`, `supercap_discharge`
  and `xjtu_sy_bearing` (all from `real_add_v2`);
- four sources of `real_v5` that the likeness filter removed entirely:
  `solar`, `robot_milling`, `splitting_saw` and `steel_energy`.

Of the 92 sources, 88 are CC BY 4.0 or CC0. The other four, with their
licences as listed above: `esa_missions` (CC BY 3.0 IGO), `ops_sat` (MIT /
CC BY 4.0), `spacecraft_telemetry` (SMAP and MSL telemetry: permissive,
with a doubt; see README.md) and `tennessee_eastman` (public domain).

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
predict and up to six others (up to five in `real_add_v2`). Recordings on uneven clocks are put on an even
grid first. Labels (fault, anomaly, remaining life) are not read. The script
is `src/01_data_generation/real_data_tables.py`.
