# What Basin is trained on

One list of all data that goes into the model, for anyone who wants to know.
The licence of each real dataset is explained in [README.md](README.md); the
credit lines are in [ATTRIBUTIONS.md](ATTRIBUTIONS.md).

State: 2026-12-22.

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
  `cmu_vtol`, `cmu_m100`, `surge_transistors`, `gan_dpt_s50` and, since
  2026-12-22 (`val_add_v5`), the drone flights `alfa`; and the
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


### `real_add_v4_batteries` (2026-12-20, 36,212 tables, at most five covariates)

Battery recordings for the coming larger models: lab cells of many
chemistries (LFP, NMC, NCA, LMO, LCO, sodium-ion, sodium-metal chloride,
lead-acid, alkaline, zinc-iodine flow), modules and packs, drive cycles,
fast charging, calendar and cycle ageing, and field data of storage
systems and home batteries. At most 1,000 tables per source. The raw
downloads were deleted after the build; see README.md, "Battery datasets,
added on 2026-12-20".

| Dataset | Source | From | Licence | Tables |
|---|---|---|---|---:|
| 100 Ah LFP prismatic cells in development, 110 cells (Morrow) | `morrow_lfp_prismatic` | Zenodo 24261116 | CC BY 4.0 | 687 |
| CALB 58 Ah NMC prismatic cells, ageing and characterisation (NEXTBMS) | `calb_nmc_prismatic` | Zenodo 25019208 | CC BY 4.0 | 798 |
| 40 Ah Lishen and 280 Ah CATL/EVE LFP cells at several depths of discharge | `lfp_dod_cycling` | Zenodo 14576042 | CC BY 4.0 | 686 |
| LG M50T 21700 cells, drive-cycle ageing (Imperial College) | `lg_m50t_drive_cycles` | Zenodo 10637534 | CC BY 4.0 | 658 |
| LG M50T 21700 cells, reference tests over ageing (Imperial College) | `lg_m50t_rpt` | Zenodo 7235858 | CC BY 4.0 | 690 |
| Parallel-connected packs under thermal gradients (Imperial College) | `parallel_packs_thermal` | Zenodo 10207731 | CC BY 4.0 | 708 |
| LG M50 cells stored under 39 conditions, reference tests (WMG) | `wmg_calendar_lgm50` | Zenodo 14577286 | CC BY 4.0 | 888 |
| Retired LFP cells, pulse tests | `retired_lfp_pulses` | Zenodo 25284388 | CC BY 4.0 | 558 |
| LMO and NMC cells, pulse tests (TBSI-Lijing) | `lijing_pulses` | Zenodo 13360631 | CC BY 4.0 | 734 |
| Nine NMC cylindrical cells of different designs, cycling | `nmc_cylindrical_9` | Zenodo 16538328 | CC BY 4.0 | 649 |
| Sunwoda cells, cycling (TBSI) | `sunwoda_cells` | Zenodo 10715209 | CC BY 4.0 | 765 |
| LFP 18650 cells aged at different C-rates (Birmingham) | `birmingham_lfp_crate` | Zenodo 22286450 | CC BY 4.0 | 724 |
| 199 NMC and LFP coin cells built by a robot (Empa) | `empa_aurora_coin` | Zenodo 15481956 | CC BY 4.0 | 793 |
| 88 coin cells under uneven, randomised usage (Cambridge) | `cambridge_uneven_coin` | Zenodo 6645536 | CC BY 4.0 | 526 |
| Second-life cells under random discharge | `che_random_discharge` | Zenodo 14622369 | CC BY 4.0 | 387 |
| Lithium-ion cells cycled with impedance check-ups (Cambridge) | `cambridge_capacity_cells` | Zenodo 3633835 | CC BY 4.0 | 392 |
| Duracell AAA alkaline cells discharged | `duracell_alkaline` | Zenodo 20802274 | CC BY 4.0 | 163 |
| Melasta LCO pouch cells, power availability tests | `melasta_lco_pouch` | Zenodo 17334615 | CC BY 4.0 | 347 |
| Sodium-ion coin cells, formation and cycling | `naion_formation_coin` | Zenodo 7981011 | CC BY 4.0 | 462 |
| Sodium-ion cells, drive-cycle and pulse tests (HiNa, Transimage) | `sodium_ion_dynamic` | Zenodo 13836819 | CC BY 4.0 | 536 |
| Sodium-ion and lithium-ion 18650 cells discharged in the cold | `naion_cold_18650` | Zenodo 17349276 | CC BY 4.0 | 862 |
| Sodium-ion 12 V starter pack, cold-start pulses | `naion_starter_pack` | Zenodo 17459188 | CC BY 4.0 | 198 |
| Sodium-metal chloride (ZEBRA) cells | `zebra_cells` | Zenodo 18258593 | CC BY 4.0 | 327 |
| Sodium-metal chloride (ZEBRA) modules | `zebra_modules` | Zenodo 18258593, Zenodo 18743065 | CC BY 4.0 | 813 |
| 1200 Ah OPzS lead-acid battery bank | `opzs_lead_acid` | Zenodo 17252822 | CC BY 4.0 | 526 |
| Zinc-iodine hybrid flow battery cells | `zinc_iodine_flow` | Zenodo 18961879 | CC BY 4.0 | 231 |
| Pouch cells with fibre Bragg grating sensors, WLTP and thermal abuse | `fbg_pouch_cells` | Zenodo 15388590 | CC BY 4.0 | 635 |
| Cells tested with active cooling, eight thermocouples | `active_cooling_cells` | Zenodo 13808866 | CC BY 4.0 | 527 |
| Tesla Model 3 2170 cells, drive cycles at six temperatures (McMaster) | `mcmaster_tesla_2170` | Borealis ZVTR4B | CC BY 4.0 | 731 |
| Porsche Taycan LG E66 cell and 12-cell module (McMaster) | `mcmaster_taycan_e66` | Borealis 7JP3NM | CC BY 4.0 | 639 |
| 72-cell PHEV pack with thermal faults made on purpose (McMaster) | `mcmaster_phev_pack_faults` | Borealis THZTJC | CC BY 4.0 | 356 |
| Turnigy Graphene 5 Ah LiPo cells, drive cycles (McMaster) | `kollmeyer_turnigy_graphene` | Mendeley 4fx8cjprxm | CC BY 4.0 | 586 |
| Samsung 30T 21700 cells, drive cycles (McMaster) | `kollmeyer_samsung_30t` | Mendeley 9xyvy2njj3 | CC BY 4.0 | 387 |
| Six second-life EV packs in grid frequency regulation (Dalhousie) | `second_life_ev_packs_fr` | Mendeley sbh8pnpnmn | CC BY 4.0 | 861 |
| CALB 58 Ah prismatic cells, characterisation and drive cycles | `calb_l148n58a_drive_cycles` | Mendeley ycx459r5c3 | CC BY 4.0 | 783 |
| A123 LFP cylindrical cell, OCV and dynamic tests | `a123_lfp_dynamic` | Mendeley p8kf893yv3 | CC BY 4.0 | 615 |
| LiFeYPO4 cells aged by constant current and WLTC | `lifeypo4_wltc_ageing` | Mendeley 47v5zdg4tw | CC BY 4.0 | 668 |
| NMC and LFP cells under DST, FUDS, UDDS and US06 cycles | `dst_fuds_drive_cycles` | Mendeley rnvb47fp4t | CC BY 4.0 | 75 |
| LFP, NCA and NMC 18650 cells, drive cycles and pulses (Malaya) | `malaya_18650_cells` | Mendeley 29kw38kzwj | CC BY 4.0 | 651 |
| Cells aged under different cooling methods | `cooling_ageing_cells` | Mendeley p98wcs3g4b | CC BY 4.0 | 580 |
| Molicel P45B 1s4p module with coolant and 22 temperatures | `molicel_p45b_module` | Zenodo 18405243 | CC BY 4.0 | 129 |
| 18S 280 Ah LFP storage pack, CCCV and drive cycle | `lfp_storage_pack_18s` | Zenodo 20816912 | CC BY 4.0 | 170 |
| 78 modules of three parallel cells at different states of health | `parallel_module_soh` | Mendeley ssrgfmb8vw | CC BY 4.0 | 454 |
| Parallel-connected cells, full factorial design of experiments | `stanford_parallel_modules` | Mendeley zh58byr53c | CC BY 4.0 | 713 |
| LG MJ1 cells aged under two-stage fast charging | `mj1_two_stage_fast_charge` | Mendeley 75dyz5mt6d | CC BY 4.0 | 536 |
| LFP two-cell series pack, pulse trains at five temperatures | `lfp_series_pack_pulses` | Zenodo 23372521 | CC BY 4.0 | 710 |
| 60 Samsung 30Q cells aged to the knee point | `samsung_30q_knee` | Mendeley zn82y35zr8 | CC BY 4.0 | 787 |
| 12 Samsung 20R cells under four fast-charging protocols | `samsung_20r_fast_charge` | Mendeley y328pbyvy4 | CC BY 4.0 | 657 |
| 228 Ah LFP mining cells, early calendar ageing | `mining_lfp_calendar` | Mendeley dhr726bk6z | CC BY 4.0 | 543 |
| Six commercial sodium-ion cells down to -42 °C (RWTH) | `sodium_ion_low_temp` | Mendeley shn72p2y8t | CC BY 4.0 | 626 |
| Grid battery storage container, nine racks at cell level | `grid_bess_racks` | Zenodo 20094787 | CC BY 4.0 | 842 |
| eVTOL battery cells under flight mission profiles (Carnegie Mellon) | `evtol_cells` | KiltHub 14226830 | CC BY 4.0 | 661 |
| Energy storage power station, cells in operation | `storage_station_cells` | Zenodo 18471156 | CC BY 4.0 | 731 |
| PV-battery systems at two sites in Myanmar, 5 min | `myanmar_pv_bess` | Zenodo 24679133 | CC BY 4.0 | 376 |
| PV and battery microgrid in Shenzhen (OpenCEM) | `opencem_microgrid` | Zenodo 21436223 | CC BY 4.0 | 424 |
| 100 home batteries, NextGen trial in the ACT | `nextgen_home_batteries` | Zenodo 14885589 | CC BY 4.0 | 699 |
| 50 Ah LFP prismatic cells ageing (SIT) | `sit_lfp_prismatic` | figshare (SIT) 32101523 | CC BY 4.0 | 569 |
| 36-cell pack, CC-CV and WLTP, BMS over CAN | `upc_pack_wltp` | CORA data2395 | CC BY 4.0 | 831 |
| LG M50LT cells, 12 drive cycles at 5 temperatures (TU Berlin) | `tub_drive_cycles` | DepositOnce depositonce-21133 | CC BY 4.0 | 693 |
| LG M50LT cells with an internal thermocouple (TU Berlin) | `tub_internal_temperature` | DepositOnce depositonce-25110 | CC BY 4.0 | 519 |
| NMC, NCA and LFP cells under randomised current (Turku) | `fairdata_random_current` | Fairdata b07462e8 | CC BY 4.0 | 808 |
| 15 LFP 18650 cells, design of experiments on ageing (TU Berlin) | `tub_lfp_doe` | DepositOnce depositonce-24800 | CC BY 4.0 | 532 |

### `real_add_v5_cps` (2026-12-21, 11,652 tables, at most five covariates)

Cyber-physical recordings of the kinds in the two benchmarks, chosen for
quality over quantity: supercapacitor ageing and a power converter, engines
(ship, airline turbofan, test-bench and tractor engines), composite and
bonded-joint fatigue, machining tool wear and chatter, and bearings and gears
run to failure. At most 1,000 tables per source. The raw downloads were
deleted after the build; see README.md, "Cyber-physical datasets, added on
2026-12-21".

| Dataset | Source | From | Licence | Tables |
|---|---|---|---|---:|
| Supercapacitors aged at 65 °C, check-ups up to 43,000 cycles (MetSuperCap, INRIM) | `metsupercap_ageing` | Zenodo community MetSuperCap | CC BY 4.0 | 366 |
| Supercapacitors and modules from -40 to +70 °C, 1,000 h float ageing (MetSuperCap) | `metsupercap_temperature` | Zenodo community MetSuperCap | CC BY 4.0 | 330 |
| 8 hybrid supercapacitors aged to 70 % under fast-charging strategies | `hybrid_supercap_fastcharge` | figshare 29153561 | CC BY 4.0 | 506 |
| 60 kVA grid converter, line-to-line and three-phase faults, 10 kHz | `converter_faults_60kva` | Zenodo 24424837 | CC BY 4.0 | 557 |
| Ship main engine and two generators, three months at 1 s (ARC Gloria) | `arc_gloria_ship` | Zenodo 18330661 | CC BY 4.0 | 617 |
| Airline turbofan take-off snapshots over 4-5 years (MAGNE) | `magne_egt_margin` | Zenodo 25364071 | CC BY 4.0 | 110 |
| Spark-ignition engine sensors at 2 kHz with exhaust-gas analyser | `si_engine_emissions` | Zenodo 25134796 | CC BY 4.0 | 544 |
| Diesel-CNG dual-fuel engine: cylinder pressure, knock, injection per crank degree | `dual_fuel_engine` | Mendeley 2yvx7f9yfm | CC BY 4.0 | 448 |
| Five tractors, about 1,245 h of field work, CAN bus at 5 Hz | `tractor_mission_profiles` | Zenodo 14619787 | CC BY 4.0 | 722 |
| Composite fan-blade panel to failure: guided waves, 16 FBG strains, machine log (MORPHO) | `morpho_fan_blade_panel` | Zenodo 14627730 | CC BY 4.0 | 478 |
| Bonded composite joints with a growing disbond, FBG strain over ~1M cycles (TU Braunschweig) | `bondline_cls_fbg` | Zenodo 16794593, Zenodo 16780390, Zenodo 16793215 | CC BY 4.0 | 396 |
| 149 carbon-fibre tubes under multiaxial fatigue (TH Köln) | `cfrp_tube_multiaxial_thk` | Mendeley jpk2t755vg | CC BY 4.0 | 626 |
| 13 carbon-epoxy coupons, 4 lay-ups, fatigued to failure (TU Delft) | `coupon_fatigue_energy` | 4TU 2b9a6683 | CC0 1.0 | 175 |
| 21 glass-fibre cross-ply specimens fatigued to fracture (TU Delft) | `eglass_crossply_fatigue` | 4TU 8b067ae3 | CC0 1.0 | 268 |
| 25 end mills from new to worn: vibration, forces, spindle current (MSTW) | `mstw_endmill` | figshare 31801795 | CC BY 4.0 | 864 |
| 7 drills run to breakage in Inconel 718: spindle and feed currents | `inconel_drilling` | DIPC Dataverse TTACDO | CC BY 4.0 | 831 |
| Thin-wall Ti6Al4V end milling: 6-axis forces, accelerations, laser distance | `ti_thin_wall_milling` | Zenodo 24503092 | CC BY 4.0 | 703 |
| Turning with chatter: boring-bar and tool-post accelerations, microphone at 160 kHz | `chatter_turning` | Mendeley hvm4wh3jzx | CC BY 4.0 | 802 |
| 45 rolling bearings run to failure: vibration, AE, temperature, torque (CEITEC) | `ceitec_bearing` | EOSC CZ m1qyd-htm14 | CC BY 4.0 | 788 |
| Two bearings run to failure at 250 rpm and variable ~50 rpm (UiA) | `uia_bearing` | DataverseNO BG1QNG, DataverseNO NZJOIS | CC0 1.0 | 387 |
| Spur gear wear run to failure, two accelerometers (UNSW) | `unsw_gear_wear` | Mendeley p2yryg9k6z | CC BY 4.0 | 240 |
| Three self-aligning ball bearings run to failure, 5-min snapshots (Ferrara) | `ferrara_bearing` | Mendeley zz8hpyx939 | CC BY 4.0 | 193 |
| Three-stage planetary gearbox run to sun-gear failure over 1,006 h (Ferrara) | `ferrara_planetary_gearbox` | Mendeley 3n94byb6fk, Mendeley w76ff4r2jh, Mendeley 4kbmt4ht46 | CC BY 4.0 | 225 |
| Vertical motor-pump with journal-bearing clearance faults, 16 channels | `journal_bearing_pump` | Mendeley x2hrn4vfrt | CC BY 4.0 | 476 |

### `real_add_v6_drone_welding` (2026-12-22, 563 tables, at most five covariates)

Two datasets that came out of the search for new validation sources; see
README.md, "Drone and welding datasets, added on 2026-12-22".

| Dataset | Source | From | Licence | Tables |
|---|---|---|---|---:|
| 52 flights of a delivery drone with two arms (University of Seville) | `eurobin_nancy` | Zenodo 14978353 | CC BY 4.0 | 233 |
| Arc current and voltage of two-wire (tandem) gas metal arc welding, 30 welds | `tandem_gmaw` | Zenodo 21824586 | CC BY 4.0 | 330 |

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
