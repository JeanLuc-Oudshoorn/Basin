# Attributions for real datasets

Credit lines for the real datasets covered in [README.md](README.md). Publish
this list with any model trained on the data (for example in the model card)
and with any copy of the data. Remove the entries of sources that end up not
being used.

Basin changes all of this data before training: it selects columns, cuts the
series into windows, resamples and normalises them. Where a licence asks that
changes be indicated, this sentence is that indication.

## Overview: every dataset in the training collections

All real datasets that tables were cut from for training, by the name of the
source in the collections (`data/01_real_tables/<collection>`). "Tables" is
the number of tables of the source in that collection. The credit lines
follow below, under the dataset's title. Simulated datasets are marked in
[TRAINING_DATA.md](TRAINING_DATA.md); the licences are explained in
[README.md](README.md).

| Source | Dataset | From | Licence | Collection | Tables |
|---|---|---|---|---|---|
| `3w` | 3W oil wells | Petrobras, through IND-Eval | CC BY 4.0 | `real_v5` | 3,950 |
| `arc_welding` | Arc welding | Zenodo 15497262 | CC BY 4.0 | `real_v5` | 3,264 |
| `aventa_turbine` | Aventa research wind turbine | Zenodo 15700928 | CC BY 4.0 | `real_v5` | 1,895 |
| `batadal` | BATADAL water network (**simulated**) | batadal.net | CC BY 4.0 | `real_v5` | 68 |
| `battery` | Lithium-ion battery cycle life (Toyota Research Institute data) | Kaggle, "Solitary Seeker" | CC BY 4.0 | `real_v5` | 296 |
| `battery_calb` | BatteryLife: zinc-ion, sodium-ion, CALB and XJTU cells | Zenodo 19688272 | CC BY 4.0 | `real_v5` | 110 |
| `battery_cycling` | NCM+NCA battery cycling | Zenodo 6405084 | CC BY 4.0 | `real_v5` | 744 |
| `battery_drive_cycles` | Battery drive cycles (Panasonic and LG cells) | Mendeley, P. Kollmeyer | CC BY 4.0 | `real_v5` | 348 |
| `battery_na_ion` | BatteryLife: zinc-ion, sodium-ion, CALB and XJTU cells | Zenodo 19688272 | CC BY 4.0 | `real_v5` | 261 |
| `battery_packs` | Battery cells and packs | Zenodo 20132842 | CC BY 4.0 | `real_v5` | 3,228 |
| `battery_xjtu` | BatteryLife: zinc-ion, sodium-ion, CALB and XJTU cells | Zenodo 19688272 | CC BY 4.0 | `real_v5` | 94 |
| `battery_zn_coin` | BatteryLife: zinc-ion, sodium-ion, CALB and XJTU cells | Zenodo 19688272 | CC BY 4.0 | `real_v5` | 540 |
| `boiler` | Industrial boiler | Kaggle, N. Manaenkov | CC BY 4.0 | `real_v5` | 315 |
| `building_meters` | Building Data Genome Project 2 | Zenodo 3887306, release v1.0 | CC BY 4.0 | `real_v5` | 3,218 |
| `caster` | Micromill continuous caster | Carnegie Mellon University, KiltHub | CC BY 4.0 | `real_v5` | 186 |
| `cnc_turning` | CNC turning | Kaggle, CETIM | CC BY 4.0 | `real_v5` | 277 |
| `composite_vessel` | Composite pressure vessels, fatigue tests | Zenodo 20035410 | CC BY 4.0 | `real_v5` | 2,281 |
| `cryogenics_plant` | Cryogenics plant of an accelerator | Zenodo 10709066 | CC BY 4.0 | `real_v5` | 1,995 |
| `district_heating` | District heating substations (PreDist) | Zenodo 19496480 | CC BY 4.0 | `real_v5` | 776 |
| `electricity` | Electricity, 370 meters | UCI 321, through IND-Eval | CC BY 4.0 | `real_v5` | 4,055 |
| `end_mill_wear` | End-mill wear on a desktop CNC | Zenodo 21845441 | CC BY 4.0 | `real_v5` | 2,438 |
| `esa_missions` | ESA Anomaly Dataset, three satellites | Zenodo 15237121 | CC BY 3.0 IGO | `real_v5` | 922 |
| `ferrosilicon` | Ferrosilicon production, sieving machine | Zenodo 7745622 | CC BY 4.0 | `real_v5` | 2,814 |
| `filter_clogging` | Filter clogging, run to failure | Kaggle, Prognostics @ HSE | CC BY 4.0 | `real_v5` | 104 |
| `fuel_cell_air_system` | Fuel cell air system, endurance run | Zenodo 3554978 | CC BY 4.0 | `real_v5` | 2,875 |
| `gas_sensor_array` | Gas sensor array | UCI 322 | CC BY 4.0 | `real_v5` | 173 |
| `gas_turbine` | Gas turbine of a power plant | UCI 551 | CC BY 4.0 | `real_v5` | 54 |
| `grid_battery` | Grid battery storage | Zenodo 22947521 | CC BY 4.0 | `real_v5` | 3,023 |
| `hydraulic` | Hydraulic test rig | UCI 447 | CC BY 4.0 | `real_v5` | 1,693 |
| `insulation_discharge` | Paper insulation under high voltage | Zenodo 23426113 | CC BY 4.0 | `real_v5` | 639 |
| `kaist_bearing` | KAIST bearing, run to failure | Mendeley 5hcdd3tdvb (copy on Kaggle) | CC BY 4.0 | `real_v5` | 2,233 |
| `kelmarsh` | Kelmarsh wind farm | Zenodo, Cubico | CC BY 4.0 | `real_v5` | 931 |
| `marine_engine` | Marine diesel engine on a test bench | Zenodo 19857425 | CC BY 4.0 | `real_v5` | 931 |
| `mars_express` | Mars Express, heater power lines | figshare 14350445 | CC0 | `real_v5` | 929 |
| `mds` | Mesa del Sol microgrid | Dryad, through IND-Eval | CC0 1.0 | `real_v5` | 5,745 |
| `metropt2` | MetroPT2, air compressor of a metro train | Zenodo 7766691 | CC BY 4.0 | `real_v5` | 1,804 |
| `metropt3` | MetroPT-3, air compressor of a metro train | UCI 791 | CC BY 4.0 | `real_v5` | 1,761 |
| `milling` | CNC mill tool wear (University of Michigan) | Kaggle, S. Sun | CC0 | `real_v5` | 160 |
| `mining_flotation` | Iron ore flotation plant | Kaggle, E. Magalhães Oliveira | CC0 | `real_v5` | 642 |
| `neats` | NEATS drilling | Australian regulator, through IND-Eval | CC BY 4.0 | `real_v5` | 2,261 |
| `nmc_pouch_cells` | NMC pouch cells | Zenodo 19387650 | CC BY 4.0 | `real_v5` | 1,988 |
| `obd_driving` | Car engine (OBD-II), 100 hours of driving | Kaggle, "Pedro" | CC BY 4.0 | `real_v5` | 856 |
| `ops_sat` | OPSSAT-AD, OPS-SAT satellite | Zenodo 15108715 | MIT / CC BY 4.0 | `real_v5` | 130 |
| `penmanshiel` | Penmanshiel wind farm | Zenodo 16807304 | CC BY 4.0 | `real_v5` | 3,371 |
| `polito_bearing` | PoliTO bearing endurance test | Zenodo 3559553 | CC BY 4.0 | `real_v5` | 448 |
| `pronto` | PRONTO multiphase flow | Zenodo, through IND-Eval | CC BY 4.0 | `real_v5` | 48 |
| `refinery_compressor` | Refinery compressor | Zenodo 14866092 | CC BY 4.0 | `real_v5` | 116 |
| `robot_milling` | Milling robot, vibration of the tool tip | Mendeley n7yrzhctrt | CC0 1.0 | `real_v5` | 62 |
| `rolling_mill` | Rolling mill bearing | Kaggle, L. Duss | CC0 | `real_v5` | 236 |
| `solar` | Solar plant output (**simulated**, NREL) | NREL, through IND-Eval | US government work | `real_v5` | 959 |
| `spacecraft_telemetry` | SMAP satellite and Curiosity rover telemetry | telemanom (NASA JPL), copy on Kaggle | BSD-style licence of the repository, with a doubt (see README.md) | `real_v5` | 276 |
| `splitting_saw` | Splitting saw | Zenodo 6337356 | CC BY 4.0 | `real_v5` | 49 |
| `steel_energy` | Steel works energy use | UCI 851 | CC BY 4.0 | `real_v5` | 18 |
| `tablet_compression` | Tablet compression | figshare, through IND-Eval | CC BY 4.0 | `real_v5` | 1,383 |
| `tennessee_eastman` | Tennessee Eastman process (**simulated**) | Harvard Dataverse (copy on Kaggle) | public domain | `real_v5` | 1,246 |
| `triaxial_bearing` | Triaxial bearing vibration | Mendeley, Kumar et al. (copy on Kaggle) | CC BY 4.0 | `real_v5` | 136 |
| `wind_turbine_scada` | Wind turbine SCADA (CAICT) | Zenodo 13284787 | CC BY 4.0 | `real_v5` | 644 |
| `cnc_changeovers` | Five-axis CNC milling with changeovers (THWS) | Zenodo 15735480 | CC BY 4.0 | `real_new_v2` | 380 |
| `hannover_milling` | Milling with varying tool wear (Leibniz University Hannover) | Mendeley zpxs87bjt8 | CC BY 4.0 | `real_new_v2` | 1,925 |
| `igbt_power_cycling` | Si IGBT under accelerated power cycling (UPC) | CORA, doi:10.34810/DATA3204 | CC BY 4.0 | `real_new_v2` | 212 |
| `paderborn_bearing` | Ball bearings run to failure (Paderborn University) | Zenodo 10868257 | CC BY 4.0 | `real_new_v2` | 59 |
| `li_plating` | Li plating and SEI growth, 45 coin cells | Mendeley m8w8sjk3vm | CC BY 4.0 | `real_add_v1` | 626 |
| `rebelion` | Samsung INR21700-50E ageing, project REBELION | e-cienciaDatos, doi:10.21950/GT4LKX | CC BY 4.0 | `real_add_v1` | 2,607 |
| `sca_bearing` | SCA bearing dataset (pulp mill) | Mendeley tdn96mkkpt | CC BY 4.0 | `real_add_v1` | 21 |
| `tempest_lfp` | 280 Ah prismatic LFP cell, project TEMPEST | Zenodo 20813753 | CC BY 4.0 | `real_add_v1` | 106 |
| `uconn_nmc` | UConn-ILCC NMC/Gr battery ageing | UConn Digital Commons, REIL Datasets 2 | CC BY 4.0 | `real_add_v1` | 600 |
| `upm_bearing` | Bearing database of the Polytechnic University of Madrid | Zenodo 3898942 | CC BY 4.0 | `real_add_v1` | 312 |
| `autobass_coin` | Robot-built coin cells, AutoBASS | Zenodo 7299473 | CC BY 4.0 | `real_add_v2` | 327 |
| `bayreuth_cells` | Lithium-ion cell ageing, 48 cells (Bayreuth) | Zenodo 15755725 | CC BY 4.0 | `real_add_v2` | 235 |
| `blade_fatigue` | Wind turbine blade in a fatigue test (ETH Zurich) | Zenodo 13692213 | CC BY 4.0 | `real_add_v2` | 161 |
| `dgen_turbofan` | DGEN 380 turbofan on a test bench (Safran Tech) | Zenodo 13860307 | CC BY 4.0 | `real_add_v2` | 283 |
| `dlr_axial_bearing` | Axial ball bearings with spalls (DLR, Tekniker) | Mendeley chwhh9n3bf | CC BY 4.0 | `real_add_v2` | 168 |
| `engine_journal_bearing` | Engine main journal bearings in a climatic chamber | Mendeley 3fcrrdjjvk | CC BY 4.0 | `real_add_v2` | 388 |
| `fmoc_composites` | Fatigue of composite laminates, acoustic emission (F-MOC, TU Delft) | Mendeley 4zm6jh8jkd | CC BY 4.0 | `real_add_v2` | 126 |
| `forklift_battery` | Lithium-ion cells under a forklift's load (Aalborg) | Mendeley yz4pttm73n | CC BY 4.0 | `real_add_v2` | 443 |
| `fuel_cell_stack` | Fuel cell stack, accelerated stress tests (FCLAB) | Mendeley dygg6swnpt | CC BY 4.0 | `real_add_v2` | 278 |
| `hust_bearing` | HUST bearings, faults of six kinds | Mendeley cbv7jyx4p9 | CC BY 4.0 | `real_add_v2` | 297 |
| `hust_lfp` | LFP cells cycled to end of life, 77 cells (HUST) | Mendeley nsc7hnsg4s | CC BY 4.0 | `real_add_v2` | 500 |
| `icnc_milling` | i-CNC milling vibration and chatter | Zenodo 15308467 | CC BY 4.0 | `real_add_v2` | 232 |
| `machine_tool_heating` | Large machine tool warming up (UPV/EHU) | Zenodo 16579804 | CC BY 4.0 | `real_add_v2` | 40 |
| `milling_force_wear` | Milling forces and tool wear, tools T01-T03 | Mendeley tczdvdhtvh | CC BY 4.0 | `real_add_v2` | 153 |
| `orc_turbogenerator` | 300 kW ORC turbogenerator (IMP PAN) | Zenodo 24497285 | CC BY 4.0 | `real_add_v2` | 32 |
| `ottawa_bearing` | Bearings at changing speed (University of Ottawa) | Mendeley v43hmbwxpm | CC BY 4.0 | `real_add_v2` | 240 |
| `redox_flow` | Zero-gap redox flow cells, 59 cells | Zenodo 21238174 | CC BY 4.0 | `real_add_v2` | 220 |
| `rzeszow_milling` | Milling cutters used until they failed (Rzeszów) | figshare 28589216 | CC BY 4.0 | `real_add_v2` | 343 |
| `screw_driving` | Industrial screw driving (TU Dortmund) | Zenodo 23853641 | CC BY 4.0 | `real_add_v2` | 360 |
| `steel_fatigue_dfos` | Steel beams in fatigue, fibre-optic strain (TU Braunschweig) | Zenodo 23033202 | CC BY 4.0 | `real_add_v2` | 15 |
| `supercap_discharge` | Supercapacitor discharge curves, 25 F and 50 F (Innsbruck) | Zenodo 19221698 | CC BY 4.0 | `real_add_v2` | 96 |
| `synchronous_generators` | Synchronous generators with internal faults (São Paulo) | Zenodo 13685630 | CC BY 4.0 | `real_add_v2` | 348 |
| `tampere_supercapacitor` | Flexible supercapacitors over 10,000 cycles (Tampere) | Zenodo 22106814 | CC BY 4.0 | `real_add_v2` | 204 |
| `trochoidal_milling` | Trochoidal milling forces and spindle power | Zenodo 23688554 | CC BY 4.0 | `real_add_v2` | 331 |
| `xjtu_sy_bearing` | XJTU-SY bearings, run to failure | Zenodo 24373802 | CC BY 4.0 | `real_add_v2` | 175 |
| `blade_guided_waves` | Guided waves through a wind turbine blade in fatigue (ETH Zurich) | Zenodo 13692213 | CC BY 4.0 | `real_add_v3` | 91 |
| `cfrp_lamb_waves` | Lamb waves in a CFRP plate from -50 to 50 °C | Zenodo 7018859 | CC BY 4.0 | `real_add_v3` | 162 |
| `cfrp_tube_fatigue` | CFRP tubes in multiaxial fatigue | Zenodo 17963959 | CC0 | `real_add_v3` | 155 |
| `gripper_wear` | 3D-printed robotic grippers run to failure (University of Porto) | Zenodo 23900128 | CC BY 4.0 | `real_add_v3` | 131 |
| `isu_ilcc_cells` | ISU-ILCC lithium-polymer cell ageing, reference tests | figshare 22582234 | CC BY 4.0 | `real_add_v3` | 125 |
| `kaist_varying_speed` | KAIST bearings at varying speed: vibration, current, speed | Mendeley j8d8pfkvj2 | CC BY 4.0 | `real_add_v3` | 119 |
| `offenburg_lfp` | Large-format LFP storage cells, check-ups (Offenburg) | Zenodo 22939281 | CC BY 4.0 | `real_add_v3` | 59 |
| `panasonic_ev_cells` | Panasonic NCR18650B cells under car load profiles | Zenodo 7896429 | CC BY 4.0 | `real_add_v3` | 110 |
| `second_life_cells` | Retired cells in a second life (Shandong University) | Zenodo 14859405 | CC BY 4.0 | `real_add_v3` | 159 |
| `sic_traction_converter` | 3.3 kV SiC MOSFET traction converter test rig | Zenodo 20395811 | CC BY 4.0 | `real_add_v3` | 32 |
| `water_tank_waves` | Guided waves through a water tank, 2012-2020 | Zenodo 18879904 | CC BY 4.0 | `real_add_v3` | 190 |
| `zema_cylinder` | Electromechanical cylinder on the ZeMA test bed | Zenodo 5185953 | CC BY 4.0 | `real_add_v3` | 110 |
| `morrow_lfp_prismatic` | 100 Ah LFP prismatic cells in development, 110 cells (Morrow) | Zenodo 24261116 | CC BY 4.0 | `real_add_v4_batteries` | 687 |
| `calb_nmc_prismatic` | CALB 58 Ah NMC prismatic cells, ageing and characterisation (NEXTBMS) | Zenodo 25019208 | CC BY 4.0 | `real_add_v4_batteries` | 798 |
| `lfp_dod_cycling` | 40 Ah Lishen and 280 Ah CATL/EVE LFP cells at several depths of discharge | Zenodo 14576042 | CC BY 4.0 | `real_add_v4_batteries` | 686 |
| `lg_m50t_drive_cycles` | LG M50T 21700 cells, drive-cycle ageing (Imperial College) | Zenodo 10637534 | CC BY 4.0 | `real_add_v4_batteries` | 658 |
| `lg_m50t_rpt` | LG M50T 21700 cells, reference tests over ageing (Imperial College) | Zenodo 7235858 | CC BY 4.0 | `real_add_v4_batteries` | 690 |
| `parallel_packs_thermal` | Parallel-connected packs under thermal gradients (Imperial College) | Zenodo 10207731 | CC BY 4.0 | `real_add_v4_batteries` | 708 |
| `wmg_calendar_lgm50` | LG M50 cells stored under 39 conditions, reference tests (WMG) | Zenodo 14577286 | CC BY 4.0 | `real_add_v4_batteries` | 888 |
| `retired_lfp_pulses` | Retired LFP cells, pulse tests | Zenodo 25284388 | CC BY 4.0 | `real_add_v4_batteries` | 558 |
| `lijing_pulses` | LMO and NMC cells, pulse tests (TBSI-Lijing) | Zenodo 13360631 | CC BY 4.0 | `real_add_v4_batteries` | 734 |
| `nmc_cylindrical_9` | Nine NMC cylindrical cells of different designs, cycling | Zenodo 16538328 | CC BY 4.0 | `real_add_v4_batteries` | 649 |
| `sunwoda_cells` | Sunwoda cells, cycling (TBSI) | Zenodo 10715209 | CC BY 4.0 | `real_add_v4_batteries` | 765 |
| `birmingham_lfp_crate` | LFP 18650 cells aged at different C-rates (Birmingham) | Zenodo 22286450 | CC BY 4.0 | `real_add_v4_batteries` | 724 |
| `empa_aurora_coin` | 199 NMC and LFP coin cells built by a robot (Empa) | Zenodo 15481956 | CC BY 4.0 | `real_add_v4_batteries` | 793 |
| `cambridge_uneven_coin` | 88 coin cells under uneven, randomised usage (Cambridge) | Zenodo 6645536 | CC BY 4.0 | `real_add_v4_batteries` | 526 |
| `che_random_discharge` | Second-life cells under random discharge | Zenodo 14622369 | CC BY 4.0 | `real_add_v4_batteries` | 387 |
| `cambridge_capacity_cells` | Lithium-ion cells cycled with impedance check-ups (Cambridge) | Zenodo 3633835 | CC BY 4.0 | `real_add_v4_batteries` | 392 |
| `duracell_alkaline` | Duracell AAA alkaline cells discharged | Zenodo 20802274 | CC BY 4.0 | `real_add_v4_batteries` | 163 |
| `melasta_lco_pouch` | Melasta LCO pouch cells, power availability tests | Zenodo 17334615 | CC BY 4.0 | `real_add_v4_batteries` | 347 |
| `naion_formation_coin` | Sodium-ion coin cells, formation and cycling | Zenodo 7981011 | CC BY 4.0 | `real_add_v4_batteries` | 462 |
| `sodium_ion_dynamic` | Sodium-ion cells, drive-cycle and pulse tests (HiNa, Transimage) | Zenodo 13836819 | CC BY 4.0 | `real_add_v4_batteries` | 536 |
| `naion_cold_18650` | Sodium-ion and lithium-ion 18650 cells discharged in the cold | Zenodo 17349276 | CC BY 4.0 | `real_add_v4_batteries` | 862 |
| `naion_starter_pack` | Sodium-ion 12 V starter pack, cold-start pulses | Zenodo 17459188 | CC BY 4.0 | `real_add_v4_batteries` | 198 |
| `zebra_cells` | Sodium-metal chloride (ZEBRA) cells | Zenodo 18258593 | CC BY 4.0 | `real_add_v4_batteries` | 327 |
| `zebra_modules` | Sodium-metal chloride (ZEBRA) modules | Zenodo 18258593, Zenodo 18743065 | CC BY 4.0 | `real_add_v4_batteries` | 813 |
| `opzs_lead_acid` | 1200 Ah OPzS lead-acid battery bank | Zenodo 17252822 | CC BY 4.0 | `real_add_v4_batteries` | 526 |
| `zinc_iodine_flow` | Zinc-iodine hybrid flow battery cells | Zenodo 18961879 | CC BY 4.0 | `real_add_v4_batteries` | 231 |
| `fbg_pouch_cells` | Pouch cells with fibre Bragg grating sensors, WLTP and thermal abuse | Zenodo 15388590 | CC BY 4.0 | `real_add_v4_batteries` | 635 |
| `active_cooling_cells` | Cells tested with active cooling, eight thermocouples | Zenodo 13808866 | CC BY 4.0 | `real_add_v4_batteries` | 527 |
| `mcmaster_tesla_2170` | Tesla Model 3 2170 cells, drive cycles at six temperatures (McMaster) | Borealis ZVTR4B | CC BY 4.0 | `real_add_v4_batteries` | 731 |
| `mcmaster_taycan_e66` | Porsche Taycan LG E66 cell and 12-cell module (McMaster) | Borealis 7JP3NM | CC BY 4.0 | `real_add_v4_batteries` | 639 |
| `mcmaster_phev_pack_faults` | 72-cell PHEV pack with thermal faults made on purpose (McMaster) | Borealis THZTJC | CC BY 4.0 | `real_add_v4_batteries` | 356 |
| `kollmeyer_turnigy_graphene` | Turnigy Graphene 5 Ah LiPo cells, drive cycles (McMaster) | Mendeley 4fx8cjprxm | CC BY 4.0 | `real_add_v4_batteries` | 586 |
| `kollmeyer_samsung_30t` | Samsung 30T 21700 cells, drive cycles (McMaster) | Mendeley 9xyvy2njj3 | CC BY 4.0 | `real_add_v4_batteries` | 387 |
| `second_life_ev_packs_fr` | Six second-life EV packs in grid frequency regulation (Dalhousie) | Mendeley sbh8pnpnmn | CC BY 4.0 | `real_add_v4_batteries` | 861 |
| `calb_l148n58a_drive_cycles` | CALB 58 Ah prismatic cells, characterisation and drive cycles | Mendeley ycx459r5c3 | CC BY 4.0 | `real_add_v4_batteries` | 783 |
| `a123_lfp_dynamic` | A123 LFP cylindrical cell, OCV and dynamic tests | Mendeley p8kf893yv3 | CC BY 4.0 | `real_add_v4_batteries` | 615 |
| `lifeypo4_wltc_ageing` | LiFeYPO4 cells aged by constant current and WLTC | Mendeley 47v5zdg4tw | CC BY 4.0 | `real_add_v4_batteries` | 668 |
| `dst_fuds_drive_cycles` | NMC and LFP cells under DST, FUDS, UDDS and US06 cycles | Mendeley rnvb47fp4t | CC BY 4.0 | `real_add_v4_batteries` | 75 |
| `malaya_18650_cells` | LFP, NCA and NMC 18650 cells, drive cycles and pulses (Malaya) | Mendeley 29kw38kzwj | CC BY 4.0 | `real_add_v4_batteries` | 651 |
| `cooling_ageing_cells` | Cells aged under different cooling methods | Mendeley p98wcs3g4b | CC BY 4.0 | `real_add_v4_batteries` | 580 |
| `molicel_p45b_module` | Molicel P45B 1s4p module with coolant and 22 temperatures | Zenodo 18405243 | CC BY 4.0 | `real_add_v4_batteries` | 129 |
| `lfp_storage_pack_18s` | 18S 280 Ah LFP storage pack, CCCV and drive cycle | Zenodo 20816912 | CC BY 4.0 | `real_add_v4_batteries` | 170 |
| `parallel_module_soh` | 78 modules of three parallel cells at different states of health | Mendeley ssrgfmb8vw | CC BY 4.0 | `real_add_v4_batteries` | 454 |
| `stanford_parallel_modules` | Parallel-connected cells, full factorial design of experiments | Mendeley zh58byr53c | CC BY 4.0 | `real_add_v4_batteries` | 713 |
| `mj1_two_stage_fast_charge` | LG MJ1 cells aged under two-stage fast charging | Mendeley 75dyz5mt6d | CC BY 4.0 | `real_add_v4_batteries` | 536 |
| `lfp_series_pack_pulses` | LFP two-cell series pack, pulse trains at five temperatures | Zenodo 23372521 | CC BY 4.0 | `real_add_v4_batteries` | 710 |
| `samsung_30q_knee` | 60 Samsung 30Q cells aged to the knee point | Mendeley zn82y35zr8 | CC BY 4.0 | `real_add_v4_batteries` | 787 |
| `samsung_20r_fast_charge` | 12 Samsung 20R cells under four fast-charging protocols | Mendeley y328pbyvy4 | CC BY 4.0 | `real_add_v4_batteries` | 657 |
| `mining_lfp_calendar` | 228 Ah LFP mining cells, early calendar ageing | Mendeley dhr726bk6z | CC BY 4.0 | `real_add_v4_batteries` | 543 |
| `sodium_ion_low_temp` | Six commercial sodium-ion cells down to -42 °C (RWTH) | Mendeley shn72p2y8t | CC BY 4.0 | `real_add_v4_batteries` | 626 |
| `grid_bess_racks` | Grid battery storage container, nine racks at cell level | Zenodo 20094787 | CC BY 4.0 | `real_add_v4_batteries` | 842 |
| `evtol_cells` | eVTOL battery cells under flight mission profiles (Carnegie Mellon) | KiltHub 14226830 | CC BY 4.0 | `real_add_v4_batteries` | 661 |
| `storage_station_cells` | Energy storage power station, cells in operation | Zenodo 18471156 | CC BY 4.0 | `real_add_v4_batteries` | 731 |
| `myanmar_pv_bess` | PV-battery systems at two sites in Myanmar, 5 min | Zenodo 24679133 | CC BY 4.0 | `real_add_v4_batteries` | 376 |
| `opencem_microgrid` | PV and battery microgrid in Shenzhen (OpenCEM) | Zenodo 21436223 | CC BY 4.0 | `real_add_v4_batteries` | 424 |
| `nextgen_home_batteries` | 100 home batteries, NextGen trial in the ACT | Zenodo 14885589 | CC BY 4.0 | `real_add_v4_batteries` | 699 |
| `sit_lfp_prismatic` | 50 Ah LFP prismatic cells ageing (SIT) | figshare (SIT) 32101523 | CC BY 4.0 | `real_add_v4_batteries` | 569 |
| `upc_pack_wltp` | 36-cell pack, CC-CV and WLTP, BMS over CAN | CORA data2395 | CC BY 4.0 | `real_add_v4_batteries` | 831 |
| `tub_drive_cycles` | LG M50LT cells, 12 drive cycles at 5 temperatures (TU Berlin) | DepositOnce depositonce-21133 | CC BY 4.0 | `real_add_v4_batteries` | 693 |
| `tub_internal_temperature` | LG M50LT cells with an internal thermocouple (TU Berlin) | DepositOnce depositonce-25110 | CC BY 4.0 | `real_add_v4_batteries` | 519 |
| `fairdata_random_current` | NMC, NCA and LFP cells under randomised current (Turku) | Fairdata b07462e8 | CC BY 4.0 | `real_add_v4_batteries` | 808 |
| `tub_lfp_doe` | 15 LFP 18650 cells, design of experiments on ageing (TU Berlin) | DepositOnce depositonce-24800 | CC BY 4.0 | `real_add_v4_batteries` | 532 |
| `metsupercap_ageing` | Supercapacitors aged at 65 °C, check-ups up to 43,000 cycles (MetSuperCap, INRIM) | Zenodo community MetSuperCap | CC BY 4.0 | `real_add_v5_cps` | 366 |
| `metsupercap_temperature` | Supercapacitors and modules from -40 to +70 °C, 1,000 h float ageing (MetSuperCap) | Zenodo community MetSuperCap | CC BY 4.0 | `real_add_v5_cps` | 330 |
| `hybrid_supercap_fastcharge` | 8 hybrid supercapacitors aged to 70 % under fast-charging strategies | figshare 29153561 | CC BY 4.0 | `real_add_v5_cps` | 506 |
| `converter_faults_60kva` | 60 kVA grid converter, line-to-line and three-phase faults, 10 kHz | Zenodo 24424837 | CC BY 4.0 | `real_add_v5_cps` | 557 |
| `arc_gloria_ship` | Ship main engine and two generators, three months at 1 s (ARC Gloria) | Zenodo 18330661 | CC BY 4.0 | `real_add_v5_cps` | 617 |
| `magne_egt_margin` | Airline turbofan take-off snapshots over 4-5 years (MAGNE) | Zenodo 25364071 | CC BY 4.0 | `real_add_v5_cps` | 110 |
| `si_engine_emissions` | Spark-ignition engine sensors at 2 kHz with exhaust-gas analyser | Zenodo 25134796 | CC BY 4.0 | `real_add_v5_cps` | 544 |
| `dual_fuel_engine` | Diesel-CNG dual-fuel engine: cylinder pressure, knock, injection per crank degree | Mendeley 2yvx7f9yfm | CC BY 4.0 | `real_add_v5_cps` | 448 |
| `tractor_mission_profiles` | Five tractors, about 1,245 h of field work, CAN bus at 5 Hz | Zenodo 14619787 | CC BY 4.0 | `real_add_v5_cps` | 722 |
| `morpho_fan_blade_panel` | Composite fan-blade panel to failure: guided waves, 16 FBG strains, machine log (MORPHO) | Zenodo 14627730 | CC BY 4.0 | `real_add_v5_cps` | 478 |
| `bondline_cls_fbg` | Bonded composite joints with a growing disbond, FBG strain over ~1M cycles (TU Braunschweig) | Zenodo 16794593, Zenodo 16780390, Zenodo 16793215 | CC BY 4.0 | `real_add_v5_cps` | 396 |
| `cfrp_tube_multiaxial_thk` | 149 carbon-fibre tubes under multiaxial fatigue (TH Köln) | Mendeley jpk2t755vg | CC BY 4.0 | `real_add_v5_cps` | 626 |
| `coupon_fatigue_energy` | 13 carbon-epoxy coupons, 4 lay-ups, fatigued to failure (TU Delft) | 4TU 2b9a6683 | CC0 1.0 | `real_add_v5_cps` | 175 |
| `eglass_crossply_fatigue` | 21 glass-fibre cross-ply specimens fatigued to fracture (TU Delft) | 4TU 8b067ae3 | CC0 1.0 | `real_add_v5_cps` | 268 |
| `mstw_endmill` | 25 end mills from new to worn: vibration, forces, spindle current (MSTW) | figshare 31801795 | CC BY 4.0 | `real_add_v5_cps` | 864 |
| `inconel_drilling` | 7 drills run to breakage in Inconel 718: spindle and feed currents | DIPC Dataverse TTACDO | CC BY 4.0 | `real_add_v5_cps` | 831 |
| `ti_thin_wall_milling` | Thin-wall Ti6Al4V end milling: 6-axis forces, accelerations, laser distance | Zenodo 24503092 | CC BY 4.0 | `real_add_v5_cps` | 703 |
| `chatter_turning` | Turning with chatter: boring-bar and tool-post accelerations, microphone at 160 kHz | Mendeley hvm4wh3jzx | CC BY 4.0 | `real_add_v5_cps` | 802 |
| `ceitec_bearing` | 45 rolling bearings run to failure: vibration, AE, temperature, torque (CEITEC) | EOSC CZ m1qyd-htm14 | CC BY 4.0 | `real_add_v5_cps` | 788 |
| `uia_bearing` | Two bearings run to failure at 250 rpm and variable ~50 rpm (UiA) | DataverseNO BG1QNG, DataverseNO NZJOIS | CC0 1.0 | `real_add_v5_cps` | 387 |
| `unsw_gear_wear` | Spur gear wear run to failure, two accelerometers (UNSW) | Mendeley p2yryg9k6z | CC BY 4.0 | `real_add_v5_cps` | 240 |
| `ferrara_bearing` | Three self-aligning ball bearings run to failure, 5-min snapshots (Ferrara) | Mendeley zz8hpyx939 | CC BY 4.0 | `real_add_v5_cps` | 193 |
| `ferrara_planetary_gearbox` | Three-stage planetary gearbox run to sun-gear failure over 1,006 h (Ferrara) | Mendeley 3n94byb6fk, Mendeley w76ff4r2jh, Mendeley 4kbmt4ht46 | CC BY 4.0 | `real_add_v5_cps` | 225 |
| `journal_bearing_pump` | Vertical motor-pump with journal-bearing clearance faults, 16 channels | Mendeley x2hrn4vfrt | CC BY 4.0 | `real_add_v5_cps` | 476 |
| `eurobin_nancy` | 52 flights of a delivery drone with two arms (University of Seville) | Zenodo 14978353 | CC BY 4.0 | `real_add_v6_drone_welding` | 233 |
| `tandem_gmaw` | Arc current and voltage of two-wire (tandem) gas metal arc welding, 30 welds | Zenodo 21824586 | CC BY 4.0 | `real_add_v6_drone_welding` | 330 |

## Credit required by the licence

**MetroPT-3 Dataset.** Davari, N., Veloso, B., Ribeiro, R. and Gama, J.
(2021). UCI Machine Learning Repository.
<https://doi.org/10.24432/C5VW3R>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in
Veloso, B., Ribeiro, R.P., Pereira, P.M. and Gama, J., "The MetroPT dataset
for predictive maintenance", *Scientific Data* 9, 764 (2022),
<https://doi.org/10.1038/s41597-022-01877-3>.

**Kelmarsh wind farm data** (the turbines' SCADA data of 2021; earlier the ERA5 file). Plumley, C. (2022). Zenodo.
<https://doi.org/10.5281/zenodo.7212475>. Released by Cubico Sustainable
Investments Ltd under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified
Copernicus Climate Change Service information (ERA5); neither the European
Commission nor ECMWF is responsible for any use made of it.

**ETT (Electricity Transformer Temperature).** Zhou, H., Zhang, S., Peng, J.,
Zhang, S., Li, J., Xiong, H. and Zhang, W., "Informer: Beyond Efficient
Transformer for Long Sequence Time-Series Forecasting", *AAAI* 2021.
<https://github.com/zhouhaoyi/ETDataset>. Licensed under
[CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/). No changed
version of this data is distributed.

**BATADAL.** Taormina, R., Galelli, S., Tippenhauer, N.O., Salomons, E.,
Ostfeld, A., Eliades, D.G. et al., "The Battle of the Attack Detection
Algorithms: Disclosing Cyber Attacks on Water Distribution Networks",
*Journal of Water Resources Planning and Management* 144 (8), 2018.
<https://www.batadal.net>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**3W Dataset.** © Petróleo Brasileiro S.A. (Petrobras).
<https://github.com/petrobras/3W>. Data files licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vargas, R.E.V. et
al., "3W Dataset 2.0.0: a realistic and public dataset with rare undesirable
real events", *Scientific Data* 13, 949 (2026),
<https://doi.org/10.1038/s41597-026-07225-z>.

**ElectricityLoadDiagrams20112014.** Trindade, A. (2015). UCI Machine
Learning Repository. <https://doi.org/10.24432/C58C86>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**NEATS offshore petroleum data.** © Commonwealth of Australia (Department of
Industry) 2026, NOPTA NEATS Public Portal.
<https://public.neats.nopta.gov.au>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**PRONTO heterogeneous benchmark dataset.** Stief, A., Tan, R., Cao, Y. and
Ottewill, J.R. (2019). Zenodo. <https://doi.org/10.5281/zenodo.1341583>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Described in Stief, A. et al., "A heterogeneous benchmark dataset for data
analytics: Multiphase flow facility case study", *Journal of Process Control*
79 (2019), 41–55, <https://doi.org/10.1016/j.jprocont.2019.04.009>.

**Pharmaceutical tablet compression data.** Žagar, J. and Mihelič, J., "Big
data collection in pharmaceutical manufacturing and its use for product
quality predictions", *Scientific Data* 9, 99 (2022),
<https://doi.org/10.1038/s41597-022-01203-x>. Data:
<https://doi.org/10.6084/m9.figshare.c.5645578.v1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Micromill Continuous Caster Process Sensor Time-Series Dataset.** Liu, Z.
(2026). Carnegie Mellon University. <https://doi.org/10.1184/R1/33432847.v1>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Time-Series of Industrial Boiler Operations.** Manaenkov, N. (2025).
Kaggle.
<https://www.kaggle.com/datasets/nikitamanaenkov/time-series-of-industrial-boiler-operations>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Lithium-Ion Battery Cycle Life Time-Series Dataset.** Solitary Seeker
(2025). Kaggle.
<https://www.kaggle.com/datasets/solitaryseeker/lithium-ion-battery-cycle-life-time-series-dataset>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Prepared from the battery cycling data of the Toyota Research Institute,
<https://data.matr.io/1/projects/5c48dd2bc625d700019f3204>: Severson, K.A.,
Attia, P.M., Jin, N. et al., "Data-driven prediction of battery cycle life
before capacity degradation", *Nature Energy* 4, 383–391 (2019),
<https://doi.org/10.1038/s41560-019-0356-8>.

**Condition monitoring of hydraulic systems.** Helwig, N., Pignanelli, E.
and Schütze, A. (2015). UCI Machine Learning Repository.
<https://doi.org/10.24432/C5CW21>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Recorded at ZeMA
gGmbH, Saarbrücken.

**Triaxial Bearing Vibration Dataset of Induction Motor under Varying Load
Conditions.** Kumar, D., Mehran, S., Shaikh, M.Z., Hussain, M., Chowdhry, B.S.
and Hussain, T. (2022). Mendeley Data, V2.
<https://doi.org/10.17632/fm6xzxnf36.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data-driven capacity estimation of commercial lithium-ion batteries from
voltage relaxation** (dataset 3, NCM+NCA cells). Zhu, J., Wang, Y., Huang, Y.,
Gopaluni, R.B., Cao, Y., Heere, M. et al. (2022). Zenodo.
<https://doi.org/10.5281/zenodo.6405084>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in
*Nature Communications* 13, 2261 (2022).

**CWRU Bearing Dataset.** Case Western Reserve University Bearing Data
Center, <https://engineering.case.edu/bearingdatacenter>, in the copy by
"brjapon" on Kaggle,
<https://www.kaggle.com/datasets/brjapon/cwru-bearing-datasets>, which is
licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Tables cut
from this data, if they are ever published, carry the same licence.

**Marine Engine Fault.** BahooToroody, A., Bondarenko, O., Abaei, M.M.,
Niki, Y. and Zio, E. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.19857425>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Refinery Compressor Sensor Data, One-Year Dataset.** Ntafalias, A.,
Chrysovalantis, S., Lamprinoudakis, P. and Kitsatoglou, A. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14866092>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Gas Turbine CO and NOx Emission Data Set.** UCI Machine Learning
Repository (2019). <https://doi.org/10.24432/C5WC95>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Described in Kaya, H., Tüfekci, P. and Uzun, E., "Predicting CO and NOx
emissions from gas turbines: novel data and a benchmark PEMS", *Turkish
Journal of Electrical Engineering and Computer Sciences* 27 (2019).

**Preventive to Predictive Maintenance** (filter clogging test bench).
Prognostics @ HSE, Esslingen University of Applied Sciences. Kaggle.
<https://www.kaggle.com/datasets/prognosticshse/preventive-to-predicitve-maintenance>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**XQuality - CNC Turning Data.** CETIM (2026). Kaggle.
<https://www.kaggle.com/datasets/cetimai/xquality-cnc-turning-data>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**OBD2 panel, Opel Corsa 2012.** "Pedro" (2026). Kaggle.
<https://www.kaggle.com/datasets/pedro2025/obd2-panel-opel-2012>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**The Politecnico di Torino rolling bearing test rig** (endurance test).
Garibaldi, L., Fasana, A., Marchesiello, S. and Daga, A.P. (2019). Zenodo.
<https://doi.org/10.5281/zenodo.3559553>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Panasonic 18650PF Li-ion Battery Data.** Kollmeyer, P. (2018). Mendeley
Data, V1. <https://doi.org/10.17632/wykht8y7tg.1>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**LG 18650HG2 Li-ion Battery Data.** Kollmeyer, P., Naguib, M. and Skells,
M. (2020). Mendeley Data, V2. <https://doi.org/10.17632/b5mj79w5w9.2>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**BatteryLife** (processed data: the Zn-ion, Na-ion and CALB sets, and the
standardised copy of the XJTU set). Tan, R., Hong, W., Tang, J., Lu, X.,
Ma, R., Zheng, X. et al. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.19688272>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The XJTU
cells are from Wang, F. (2024), Zenodo,
<https://doi.org/10.5281/zenodo.10963339> ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), described in "Physics-informed
neural network for lithium-ion battery degradation stable modeling and
prognosis", *Nature Communications* (2024).

**PreDist Dataset** (district heating substations). Roelofs, C., Bastidas
Guevara, E., Hugo, T., Faulstich, S. and Cadenbach, A. (2026), data of
enercity Netz GmbH. Zenodo. <https://doi.org/10.5281/zenodo.19496480>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Industrial Big Data Innovation Platform SCADA Dataset** (wind turbines).
China Academy of Information and Communications Technology (2024). Zenodo.
<https://doi.org/10.5281/zenodo.13284787>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Sensor data from industrial splitting saw machine.** Fordal, J.M. (2022).
Zenodo. <https://doi.org/10.5281/zenodo.6337356>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Steel Industry Energy Consumption.** UCI Machine Learning Repository
(2021), data of DAEWOO Steel Co. Ltd. <https://doi.org/10.24432/C52G8C>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Gas sensor array under dynamic gas mixtures.** Fonollosa, J. (2015). UCI
Machine Learning Repository. <https://doi.org/10.24432/C5WP4C>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Partial discharge run-to-failure dataset of oil-impregnated paper
insulation.** Yan, S., Popov, M. and Ghaffarian Niasar, M., Delft University
of Technology (2026). Zenodo. <https://doi.org/10.5281/zenodo.23426113>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset of Fatigue Testing on Type III CFRP Composite Pressure Vessels
Using a Hydraulic Impulse Test Stand.** Deutschmann, T., Laukotka, F.,
Schmidt, J., Ferreira, C., Eisenbart, B., Otto, K. and Krause, D. (2026).
Zenodo. <https://doi.org/10.5281/zenodo.20035410>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Vibration dataset: end-mill wear monitoring on a desktop CNC at 64 kHz.**
Aqifi, B., University of Tetova (2026). Zenodo. <https://doi.org/10.5281/zenodo.21845441>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Metal Arc Welding** (predictive quality arc welding dataset). Hahn, Y.,
Königsfeld, A., Tercan, H., Buchholz, G., Purrio, M., Angerhausen, M.,
Meyes, R. and Meisen, T. (2025). Zenodo. <https://doi.org/10.5281/zenodo.15497262>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**MetroPT2: A Benchmark dataset for predictive maintenance.** Veloso, B.,
Gama, J., Ribeiro, R. and Pereira, P. (2022). Zenodo. <https://doi.org/10.5281/zenodo.7766691>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Aventa AV-7 (6kW) IET-OST Research Wind Turbine SCADA.** Barber, S.,
Hammer, F., Hilfiker, L. and Marykovskiy, Y. (2025). Zenodo. <https://doi.org/10.5281/zenodo.15700928>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Grid-Scale BESS Operational Datasets for Battery Modeling Research.**
Crawford, A. and Thompson, J., Pacific Northwest National Laboratory (2026).
Zenodo. <https://doi.org/10.5281/zenodo.22947521>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: Resolving inter-cell heterogeneity to mitigate degradation
amplification in battery packs.** He, Y., Deng, Z., Huang, H.-Z., Liu, Y.,
Busch, P.A., Tang, X., Hu, X. and Li, W. (2026). Zenodo. <https://doi.org/10.5281/zenodo.20132842>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Ball Bearing Vibration, and Temperature Run-to-Failure Dataset.** Jung, W.,
Yun, S., Kim, J. and Park, Y.-H., KAIST (2023). Mendeley Data, V5.
<https://doi.org/10.17632/5hcdd3tdvb.5>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The files were taken from an unchanged copy on Kaggle
(<https://www.kaggle.com/datasets/sujaykapadnis/ball-bearing-run-to-failure-dataset>).

**Vibration Sensor and Process Data from Ferrosilicon Production.** Waszak,
M., Roman, D., Pultier, A., Moen, T., Hansen, A., Bouquet, G. and Ma, X.
(2023), data of Elkem. Zenodo. <https://doi.org/10.5281/zenodo.7745622>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Results of experiments on BoP components** (air compressor and humidifier
of a fuel cell system, Giantleap project). Eckert, P. (2019).
Zenodo. <https://doi.org/10.5281/zenodo.3554978>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Causal Learning at ESS: A Time Series Benchmark** (accelerator cryogenics
plant). Rathsman, K., Nilsson, P. and Mogensen, S.W., European Spallation
Source (2024). Zenodo. <https://doi.org/10.5281/zenodo.10709066>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Five ageing datasets for NMC lithium-ion pouch cells.** Pavlov, R. and
Busteros, G. (2026). Zenodo. <https://doi.org/10.5281/zenodo.19387650>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Penmanshiel wind farm data.** Plumley, C. and Takeuchi, R. (2025).
Zenodo. <https://doi.org/10.5281/zenodo.16807304>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**The Building Data Genome Project 2.** Miller, C., Kathirgamanathan, A.,
Picchetti, B., Arjunan, P., Park, J.Y., Nagy, Z., Raftery, P., Hobson, B.W.,
Shi, Z. and Meggers, F. (2020). Scientific Data 7, 368. Release v1.0 on
Zenodo, <https://doi.org/10.5281/zenodo.3887306>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**ESA Anomaly Dataset.** European Space Agency, with Airbus Defence and
Space and KP Labs (2025). Zenodo. <https://doi.org/10.5281/zenodo.15237121>.
Described in Kotowski, K., Haskamp, C., Andrzejewski, J. et al., European
Space Agency Benchmark for Anomaly Detection in Satellite Telemetry.
Licensed under
[CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/). The data
was changed: pieces were cut from it and channels were put side by side.

**OPSSAT-AD, anomaly detection dataset for satellite telemetry.** Ruszczak,
B., Kotowski, K., Evans, D. and Nalepa, J. (2024). Zenodo.
<https://doi.org/10.5281/zenodo.15108715>. Copyright (c) 2024 KP Labs.
Licensed under the MIT licence in the record (the record itself states
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**Thermal Power Consumption of the Mars Express Spacecraft (5 minute
resolution).** Petković, M., Lucas, L., Levatić, J., Breskvar, M., Stepišnik,
T., Kostovska, A., Panov, P., Osojnik, A., Boumghar, R., Martínez-Heras,
J. A., Godfrey, J., Donati, A., Džeroski, S., Simidjievski, N., Ženko, B. and
Kocev, D. (2022). figshare.
<https://doi.org/10.6084/m9.figshare.14350445.v1>. Released under
[CC0](https://creativecommons.org/publicdomain/zero/1.0/); named here by
choice, not by obligation.

**Data for: Active Vibration Suppression in Robotic Milling using Optimal
Control R2.** Nguyen, V., Johnson, J. and Melkote, S. (2020). Mendeley Data,
version 2. <https://doi.org/10.17632/n7yrzhctrt.2>. Released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); named here by
choice, not by obligation.

**SMAP and MSL spacecraft telemetry.** Hundman, K., Constantinou, V.,
Laporte, C., Colwell, I. and Soderstrom, T. (2018). Detecting Spacecraft
Anomalies Using LSTMs and Nonparametric Dynamic Thresholding. KDD 2018.
<https://github.com/khundman/telemanom>. Copyright (c) 2018, California
Institute of Technology ("Caltech"). U.S. Government sponsorship
acknowledged. Used under the licence of that repository (see README.md for
how far it covers the data). The files were taken from the copy the
repository points to
(<https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl>).
The names of Caltech and the Jet Propulsion Laboratory may not be used to
endorse this project.

**IND-Eval** (the compilation through which 3W, Electricity, Mesa del Sol,
MetroPT-3, NEATS, PRONTO, Solar and tablet compression were obtained).
Cognite. <https://huggingface.co/datasets/cognitedata/IND-Eval>, release
v0.1.3. Licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The data
was changed by IND-Eval's preparation scripts and again by Basin.

**SKAB** (only if it is used; README.md advises against). Katser, I.D. and
Kozitsin, V.O. (2020). Skoltech Anomaly Benchmark (SKAB). Kaggle.
<https://doi.org/10.34740/KAGGLE/DSV/1693952>. Licensed under
[GPL 3.0](https://www.gnu.org/licenses/gpl-3.0.html).

**Dataset of electrical and thermal measurements of Si IGBT under accelerated
power-cycling aging.** Pérez-Farré, Q., Paredes Camacho, A., López Torres, C.
and Garcia Espinosa, A., Universitat Politècnica de Catalunya (2026). CORA.
Repositori de Dades de Recerca, V1.1. <https://doi.org/10.34810/DATA3204>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Production Data Set for Five-Axis CNC Milling with Multiple Changeovers.**
Engelmann, B., Schmitt, A.-M. and Martinez, M., Technical University of
Applied Sciences Würzburg-Schweinfurt (2025). Zenodo, version 1.0.1.
<https://doi.org/10.5281/zenodo.15735480>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Run-to-failure data set of ball bearings subjected to time-varying load and
speed conditions.** Aimiyekagbon, O.K., Chair of Dynamics and Mechatronics
(LDM), Paderborn University (2024). Zenodo.
<https://doi.org/10.5281/zenodo.10868257>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Only the temperatures and operating conditions per snapshot are used.

**Multivariate time series data of milling processes with varying tool wear
and machine tools.** Stiehl, T., Leibniz University Hannover (2023). Mendeley
Data, version 3. <https://doi.org/10.17632/zpxs87bjt8.3>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**280 Ah prismatic LFP cell: characterisation and aging data.** Gray, R. and
Vagg, C. (2026). Zenodo. <https://doi.org/10.5281/zenodo.20813753>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Battery Degradation Dataset - Li Plating And SEI Growth.** Yao, J., Gao,
Q., Gao, T. and Jiang, B. (2024). Mendeley Data, version 2.
<https://doi.org/10.17632/m8w8sjk3vm.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**SCA bearing dataset.** Lundström, A. and O'Nils, M. (2024). Mendeley Data,
version 2. <https://doi.org/10.17632/tdn96mkkpt.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only figures per
vibration snapshot are used.

**Bearing Database.** Soto-Ocampo, C.R., Mera, J.M., Cano-Moreno, J.D. and
Garcia-Bernardo, J.L., Polytechnic University of Madrid (2020). Zenodo,
version V1. <https://doi.org/10.5281/zenodo.3898942>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**A dataset on aging and characterization of Samsung INR21700-50E
lithium-ion cells.** Ponce Alcantara, S., Martin Villalba, C., Rubio
González, M.A., Sanz, V., Sanchez, G. and Urquia, A. (2026). e-cienciaDatos.
<https://doi.org/10.21950/GT4LKX>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**UConn-ILCC NMC/Gr Battery Aging Dataset.** Nowacki, B., Schmitt, T.,
Aquino, P. and Hu, C. (2025). REIL Datasets 2, University of Connecticut.
<https://digitalcommons.lib.uconn.edu/reil_datasets/2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**A new open dataset from a milling process – data for classification and
estimation of tool life.** Piecuch, G. and Żabiński, T., Rzeszów University
of Technology (2025). figshare. <https://doi.org/10.6084/m9.figshare.28589216.v1>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Described in *Scientific Data* (2025),
<https://doi.org/10.1038/s41597-025-04923-y>. Only some of the milling
cycles are used.

**Measured milling-force and tool-wear data with reproducibility materials
for monitoring-scheme selection.** Du, Y. (2026). Mendeley Data, version 1.
<https://doi.org/10.17632/tczdvdhtvh.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the force
records of tools T01 to T03 are used.

**XJTU-SY Bearing Datasets.** Wang, B., Lei, Y., Li, N. and Li, N., Xi'an
Jiaotong University and Changxing Sumyoung Technology (2018); uploaded by
Wang, B. to Zenodo (2026), <https://zenodo.org/records/24373802>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in
"A Hybrid Prognostics Approach for Estimating Remaining Useful Life of
Rolling Element Bearings", *IEEE Transactions on Reliability* 69(1), 401-412
(2020), <https://doi.org/10.1109/TR.2018.2882682>.

**i-CNC Use Case: Vibration data and associated Chatter indication during
milling process with CNC machines.** CNC Solutions, LMS Lab / University of
Patras and Fogus Innovations & Services P.C. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.15308467>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Created in the
TrialsNet project (Horizon-SNS-JU-2022, GA 101095871).

**Physics-guided machine learning for trochoidal milling: force and power
prediction and limits of cross-diameter generalisation** (dataset).
Urbikain Pelayo, G. and Olvera Trejo, D. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.23688554>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Wind turbine blade structural health monitoring dataset.** Sieber, P.,
Kudela, P., Soman, R. and Chatzi, E., ETH Zurich and the Institute of Fluid
Flow Machinery, Polish Academy of Sciences (2024). Zenodo, version 1.0.
<https://doi.org/10.5281/zenodo.13692213>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The curated strains (`blade_fatigue`) and
the averaged guided waves (`blade_guided_waves`) are used.

**Distributed Strain-Based Structural Health Monitoring of Steel Structures
from Fatigue Tests to Operational Bridge Conditions** (dataset). Brenner, C.,
Technische Universität Braunschweig (2026). Zenodo.
<https://doi.org/10.5281/zenodo.23033202>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Supercapacitor Discharge Measurements 25F and 50F DUT-Sets.** Hanschek,
A.J., Dusini, S., Tatschl, G., Horn, A. and Grbović, P., University of
Innsbruck (2026). Zenodo, version 1.0.
<https://doi.org/10.5281/zenodo.19221698>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for publication: "Charge-storage evolution of TiO2 ALD-coated AC
flexible supercapacitors over long-term cycling".** Vitto, R.I.,
Pourkheirollah, H., Keskinen, J., Berger, P. and Mäntysalo, M., Tampere
University (2026). Zenodo. <https://doi.org/10.5281/zenodo.22106814>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**PEMFC system accelerate stress test.** He, Q., Harel, F., Li, Z., Yousfi
Steiner, N. and Hissel, D., FCLAB, Université Marie et Louis Pasteur and
Université Gustave Eiffel (2026). Mendeley Data, version 3.
<https://doi.org/10.17632/dygg6swnpt.3>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Vibroacoustic dataset of DGEN 380 turbofan test bench.** Karkafi, F. and
El Badaoui, M., Safran Tech (2024). Zenodo.
<https://doi.org/10.5281/zenodo.13860307>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Fatigue Monitoring of Composites (F-MOC) dataset.** Komninos, P.,
Kontogiannis, A., Eleftheroglou, N. and Zarouchas, D., Delft University of
Technology (2024). Mendeley Data, version 1.
<https://doi.org/10.17632/4zm6jh8jkd.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
acoustic emission databases are used, not the camera images.

**The Dataset for: Real-time personalized health status prediction of
lithium-ion batteries using deep transfer learning.** Yuan, Y., Ma, G. and
Xu, S., Huazhong University of Science and Technology (2022). Mendeley Data,
version 2. <https://doi.org/10.17632/nsc7hnsg4s.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Degradation path indicators for lithium-ion batteries.** Röder, F.,
Plank, C., Danzer, M.A. and Ramasubramanian, S., University of Bayreuth
(2025). Zenodo, version 1. <https://doi.org/10.5281/zenodo.15755725>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Zero-gap redox flow battery cycling data (KCrPDTA | K4Fe(CN)6, 59 cells).**
Virk, B.D., Celik, R. and Reber, D. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.21238174>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
cycling results in `BatteryData.zip` are used.

**Cycling Data of 64 Cells manufactured by AutoBASS.** Zhang, B., Merker,
L., Sanin, A. and Stein, H. (2022). Zenodo, version 2.
<https://doi.org/10.5281/zenodo.7299473>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in
"Robotic cell assembly to accelerate battery research", *Digital Discovery*
(2022), <https://doi.org/10.1039/D2DD00046F>.

**Lithium-ion battery degradation dataset based on a realistic forklift
operation profile.** Vilsen, S.B. and Stroe, D.-I., Aalborg University
(2023). Mendeley Data, version 2. <https://doi.org/10.17632/yz4pttm73n.2>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Only some ageing rounds are used.

**Vibration dataset of main journal bearings in internal combustion engines
under diverse climatic and varying operating conditions.** Riaz, M.N.,
Hamza, A., Jabbar, H., Abbas, M. and Tiwana, M.I. (2024). Mendeley Data,
version 5. <https://doi.org/10.17632/3fcrrdjjvk.5>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Vibration Data for Axial Ball Bearings and Spall Faults.** Ismail, M.,
Windelberg, J., Bierig, A., Bravo-Imaz, I. and Arnaiz, A., German Aerospace
Center (DLR) and IK4-Tekniker (2022). Mendeley Data, version 2.
<https://doi.org/10.17632/chwhh9n3bf.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Bearing Vibration Data under Time-varying Rotational Speed Conditions.**
Huang, H. and Baddour, N., University of Ottawa (2019). Mendeley Data,
version 2. <https://doi.org/10.17632/v43hmbwxpm.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**HUST bearing: a practical dataset for ball bearing fault diagnosis.**
Hong, H.S. and Thuan, N., Hanoi University of Science and Technology
(2023). Mendeley Data, version 3. <https://doi.org/10.17632/cbv7jyx4p9.3>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Industrial screw driving dataset collection: Time series data for process
monitoring and anomaly detection.** West, N. and Deuse, J., TU Dortmund
University (2026). Zenodo, version 1.2.4.
<https://doi.org/10.5281/zenodo.23853641>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Electrical signals dataset from fixed-speed and variable-speed synchronous
generators under healthy and faulty conditions.** Tominaga, R.N. et al.,
University of São Paulo (2024). Zenodo (release v1.0.2 of
InnovaPower/MitDev-Eletrica), <https://doi.org/10.5281/zenodo.13685630>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
(LICENSE.txt of the release). Described in *Data in Brief* 57 (2024).

**Measurement data from a 300 kW ORC turbogenerator with tilting-pad journal
bearings lubricated with siloxane MM (2023 tests).** Bagiński, P., Institute
of Fluid-Flow Machinery, Polish Academy of Sciences, and Antczak, Ł., Marani
Sp. z o.o. (2026). Zenodo. <https://doi.org/10.5281/zenodo.24497285>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Large scale machine tool axes heating data: 49 thermocouples, 14 Integral
Deformation Sensors.** Sáinz de la Maza García, Á., Sastoque Pinilla, L. and
López de Lacalle, L.N., University of the Basque Country (2025). Zenodo.
<https://doi.org/10.5281/zenodo.16579804>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Run-to-failure vibration dataset of 3D-printed robotic grippers.** Mota, P.,
Faculty of Engineering, University of Porto (2026). Zenodo, version 1.0.
<https://doi.org/10.5281/zenodo.23900128>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in an
article in *Applied Sciences*, <https://doi.org/10.3390/app162110974>. Arms 1
and 2 are used.

**Sensor data set of one electromechanical cylinder at ZeMA testbed (ZeMA DAQ
and Smart-Up Unit).** Dorst, T., Gruber, M. and Vedurmudi, A.P., ZeMA and
PTB (2021). Zenodo. <https://doi.org/10.5281/zenodo.5185953>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for publication "Test Rig for Investigation of New Generation of
3.3kV SiC MOSFET Based Traction Converters".** Peroutka, Z., Drábek, P.,
Molnár, J., Jára, M., Suchý, O., Janouš, Š., Mitsui, Y., Morisaki, S.,
Horiguchi, T., Mukunoki, Y. and Peroutka, A. (2025). Zenodo.
<https://zenodo.org/records/20395811>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the mission
profile logs are used.

**Temperature-dependent Lamb wave signals in highly anisotropic CFRP.**
Kudela, P., Institute of Fluid Flow Machinery, Polish Academy of Sciences
(2022). Zenodo. <https://doi.org/10.5281/zenodo.7018859>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Guided Wave SHM Data taken from Water Tank 2012-2020.** Croxford, A. and
Kamath, N.S. (2026). Zenodo. <https://doi.org/10.5281/zenodo.18879904>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Vibration and Motor Current Dataset of Rolling Element Bearing Under Varying
Speed Conditions for Fault Diagnosis: Subset3.** Jung, W., Kim, S.-H., Yun,
S., Bae, J. and Park, Y.-H., KAIST and Hyundai Motor Group (2023). Mendeley
Data, version 7. <https://doi.org/10.17632/j8d8pfkvj2.7>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only run 5 of
the four bearing states is used.

**ISU-ILCC Battery Aging Dataset.** Thelen, A., Li, T., Liu, J., Tischer, C.
and Hu, C., Iowa State University and Iowa Lakes Community College (2023).
Iowa State University DataShare (figshare), version 2.
<https://doi.org/10.25380/iastate.22582234.v2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
reference tests of 40 cells are used.

**Data for: Deep sorting of reused batteries for enabling long-term
consistency grouping with unknown prior conditions.** Wang, S., Gao, F. and
Tian, H., Shandong University (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14859405>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
second-life phase is used.

**Research data: Degradation modes of large-format stationary-storage
LFP-based lithium-ion cells during calendaric and cyclic aging.** Yagci,
M.C., Richter, O., Behmann, R. and Bessler, W.G., Offenburg University of
Applied Sciences (2026). Zenodo, version 1.1.
<https://doi.org/10.5281/zenodo.22939281>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The record asks
that the journal paper be cited as well: Yagci, M.C. et al., *Journal of
Energy Storage* 124, 116774 (2025),
<https://doi.org/10.1016/j.est.2025.116774>. Only the check-up tests are
used.

**Ageing Data of Lithium-ion "Panasonic NCR18650B" Battery Cells.**
Galijatovic, E., Rubesa-Zrim, J., Pichler, F. and Scharrer, M.K., VIRTUAL
VEHICLE Research GmbH (2023). Zenodo, version 1.0.0.
<https://doi.org/10.5281/zenodo.7896429>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Six of the 116
cells are used.

The battery datasets of the collection `real_add_v4_batteries`
(2026-12-20) follow. All are licensed CC BY 4.0.

**Data from the development of 100 Ah LFP-graphite prismatic battery cells.**
Parmananda, M. and Watremetz, B. (2026). Zenodo, version 1.0.1.
<https://doi.org/10.5281/zenodo.24261116>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme asks
that the concept DOI <https://doi.org/10.5281/zenodo.20640029> or this
version's DOI be cited.

**Characterization, ageing and post-mortem dataset of commercial 58Ah
prismatic NMC cells.** Medina, R., Lodge, A.A., Hoekstra, F., Wilkins, S.,
Cupid, D., Bekzhanov, A., Dvorak, D., Kapeller, H., Moškon, J., Mele, I. and
Katrašnik, T. (2026). Zenodo. <https://doi.org/10.5281/zenodo.25019208>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
readme asks that the paper of the same title be cited. The teardown data is
not used.

**Dataset for 'Smart Health Evaluation for Lithium-ion Battery with
Super-short-segment Charging'.** Li, Q. (2024). Zenodo.
<https://doi.org/10.5281/zenodo.14576042>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). One cell of 8 of
the 15 conditions is used.

**Data from: "Lithium-ion battery degradation: comprehensive cycle ageing data
and analysis for commercial 21700 cells".** Kirkaldy, N., Samieian, M.A.,
Offer, G., Marinescu, M. and Patel, Y., Imperial College London (2024).
Zenodo, version 1. <https://doi.org/10.5281/zenodo.10637534>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: *Journal of
Power Sources* (2024), <https://doi.org/10.1016/j.jpowsour.2024.234185>. Only
15 raw files of the drive-cycle ageing experiment (Expt 4) are used.

**Data from: "Lithium-ion battery degradation: measuring rapid loss of active
silicon in silicon-graphite composite electrodes".** Kirkaldy, N., Samieian,
M.A., Offer, G.J., Marinescu, M. and Patel, Y., Imperial College London
(2022). Zenodo. <https://doi.org/10.5281/zenodo.7235858>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: *ACS Applied
Energy Materials* (2022), <https://doi.org/10.1021/acsaem.2c02047>.

**Underlying dataset for battery pack degradation - Understanding aging in
parallel-connected lithium-ion batteries under thermal gradients.** Naylor
Marlow, M. and Wu, B., Imperial College London (2023). Zenodo.
<https://doi.org/10.5281/zenodo.10207731>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 48 of the pack
cycling logs are used.

**WMG Calendar Ageing Dataset - LGM50 Commercial Cells (39 Storage
Conditions).** Kuzhiyil, J.A. and Widanage, W.D., WMG, University of Warwick
(2024). Zenodo, version 1. <https://doi.org/10.5281/zenodo.14577286>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The record
asks that Kuzhiyil, J.A. et al., *Applied Energy* (2025),
<https://doi.org/10.1016/j.apenergy.2024.125221>, be cited. The reference
tests are used.

**The informativeness of pulse excitation for quantifying capacity loss in
retired lithium-ion batteries.** Tao, S., Xia, C., Liang, C., Tang, Y., Jiang,
S., Lee, J., Yu, M., Wang, J., Dong, D. and Mo, H. (2026). Zenodo, version
1.0.0. <https://doi.org/10.5281/zenodo.25284388>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Part of the
pulse-test workbooks is used.

**Pulse Voltage Response Generation: TBSI-Lijing Battery Dataset.** Tao, S.
and Ma, G. (2024). Zenodo. <https://doi.org/10.5281/zenodo.13360631>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw
workbooks of 9 cells of each of 4 cell types are used.

**Data for: Uncovering the Impact of Battery Design Parameters on Health and
Lifetime Using Short Charging Segments.** Guo, W. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.16538328>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme asks
that the paper be cited. Only the measured data is used, not the simulated
(digital twin) part.

**TBSI Sunwoda Battery Dataset.** Tao, S. (2024). Zenodo.
<https://doi.org/10.5281/zenodo.10715209>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Experimental Dataset for Cycle Ageing of LFP 18650 Lithium-Ion Batteries
under Different Charge and Discharge C-Rates.** Japar, N.R., Al-Sagheer, Y.
and Steinberger-Wilckens, R., University of Birmingham (2026). Zenodo, version
1.0. <https://doi.org/10.5281/zenodo.22286450>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for publication "Toward an Autonomous Robotic Battery Materials
Research Platform Powered by Automated Workflow and Ontologized Findable,
Accessible, Interoperable, and Reusable Data Management".** Svaluto-Ferro, E.,
Kimbell, G., Kim, Y., Plainpan, N., Kunz, B., Scholz, L., Laeubli, R., Becker,
M., Reber, D., Kraus, P., Kühnel, R.-S. and Battaglia, C., Empa (2025).
Zenodo. <https://doi.org/10.5281/zenodo.15481956>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: *Batteries &
Supercaps* (2025), <https://doi.org/10.1002/batt.202500155>.

**Impedance-based forecasting of battery performance amid uneven usage.**
Jones, P., Stimming, U. and Lee, A., University of Cambridge (2021). Zenodo,
version 2. <https://doi.org/10.5281/zenodo.6645536>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: Unlocking Interpretable Prediction of Battery Random Discharge
Capacity with Domain Adaptative Physics Constraint.** Che, Y. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14622369>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The record asks
that the paper be cited: <https://doi.org/10.1002/aenm.202405506>.

**Identifying degradation patterns of lithium ion batteries from impedance
spectroscopy using machine learning.** Zhang, Y., Tang, Q., Zhang, Y., Wang,
J., Stimming, U. and Lee, A.A., University of Cambridge (2020). Zenodo.
<https://doi.org/10.5281/zenodo.3633835>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The impedance
spectra are not used.

**Duracell MN2400 (AAA / LR03) alkaline battery cell dataset.** Clark, S. and
Stokes-Rodriguez, K. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.20802274>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset: Power Availability in Lithium-Ion Batteries Using Full Factorial
Design of Experiments.** Schommer, A. and Sciortino, D.D. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.17334615>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Formation and cycling data for Na-ion batteries from high-throughput
synthesis, coating, and assembly.** Nuss, L., Merker, L., Zhang, B. and Stein,
H. (2023). Zenodo, version 1. <https://doi.org/10.5281/zenodo.7981011>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: Accurate state-of-charge estimation for sodium-ion batteries based
on a low-complexity model with hierarchical learning.** Wang, S., Gao, F.,
Tian, H., Zhang, Y. and Pan, W. (2024). Zenodo.
<https://doi.org/10.5281/zenodo.13836819>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: *Journal of
Energy Storage* (2024), <https://doi.org/10.1016/j.est.2024.112571>.

**Dataset of "Low-Temperature Discharging Performance Comparison of Sodium-Ion
and Lithium-Ion Cylindrical Batteries".** Knap, V., Kasper, J., Bouzek, K. and
Paušová, Š. (2025). Zenodo, version 1.
<https://doi.org/10.5281/zenodo.17349276>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for Suitability of Sodium-Ion Based Battery Pack as a Cold-Start
Alternative to a Conventional 12V/15Ah Lead Acid Starter Battery.** Finsterle,
T., Kasper, J., Paušová, Š. and Bouzek, K. (2025). Zenodo, version 1.
<https://doi.org/10.5281/zenodo.17459188>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the sodium-ion
pack is used.

**Dataset for publication "Cycling performance of sodium-metal chloride
battery cells and modules based on iron and zinc".** Nash, W., Svaluto-Ferro,
E., Zboray, R., Vagliani, F., Basso, D., Turconi, A., Pozzi, A., Battaglia,
C., Weber, N., Weier, T. and Heinz, M. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.18258593>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: *Advanced
Energy Materials* (2026), <https://doi.org/10.1002/aenm.71236>. The CT scans
are not used.

**Dataset for publication "Comparative performance and partial load cycling of
sodium-metal chloride battery modules with mixed-metal Fe,Zn and Ni,Fe
cells".** Svaluto-Ferro, E., Nash, W., Zboray, R., Vagliani, F., Basso, D.,
Turconi, A., Pozzi, A., Battaglia, C., Weber, N., Weier, T. and Heinz, M.
(2026). Zenodo. <https://doi.org/10.5281/zenodo.18743065>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Experimental Dataset of Charge and Discharge Patterns in a 1200Ah OpzS
Battery Bank.** Rocha-Henríquez, F.J., Aguasca Colomo, R. and Méndez, M.
(2025). Zenodo. <https://doi.org/10.5281/zenodo.17252822>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for Understanding the degradation process in zinc-iodine hybrid flow
batteries.** Richtr, P., Mazúr, P., Bouzek, K. and Paušová, Š. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.18961879>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Referenceless Surface FBG Sensors on Pouch cells - raw data: Calibration
data, constant current validation, WLTP validation, thermal abuse.**
Hebenbrock, A., Li, F., Schade, W. and Turek, T. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.15388590>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper:
*Electrochimica Acta* (2025),
<https://doi.org/10.1016/j.electacta.2025.146975>.

**Investigation of the influence of active cooling on battery cell testing -
Measurement Data.** Röder, F., Birner, D., Schweiger, M. and Danzer, M.A.
(2024). Zenodo. <https://doi.org/10.5281/zenodo.13808866>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Report:
<https://doi.org/10.5281/zenodo.13772461>.

**Tesla Model 3 2170 Li-ion Cell Dataset and Battery SOC Estimation Blind
Modeling Tool.** Kollmeyer, P.J., Khanum, F., Naguib, M. and Emadi, A.,
McMaster University (2023). Borealis, version 3.
<https://doi.org/10.5683/SP3/ZVTR4B>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the open data
is used, not the tools.

**Fast Charging and Characterization Dataset for Porsche Taycan LG E66 Battery
Cell and Module.** Uwalaka, L., Yao, Q., Duque, J. and Kollmeyer, P.J.,
McMaster University (2024). Borealis, version 1.
<https://doi.org/10.5683/SP3/7JP3NM>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: ITEC 2024,
<https://doi.org/10.1109/ITEC60657.2024.10599015>.

**Battery Pack with Introduced Faults Dataset - Air Cooled SBLimotive 5Ah.**
Naguib, M., Kollmeyer, P., Chen, J. and Emadi, A., McMaster University (2025).
Borealis, version 1. <https://doi.org/10.5683/SP3/THZTJC>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paper: Naguib, M.
et al., *Communications Engineering* (2025).

**Turnigy Graphene 5000mAh 65C Li-ion Battery Data.** Kollmeyer, P. and
Skells, M., McMaster University (2020). Mendeley Data, version 1.
<https://doi.org/10.17632/4fx8cjprxm.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Samsung INR21700 30T 3Ah Li-ion Battery Data.** Kollmeyer, P. and Skells,
M., McMaster University (2023). Mendeley Data, version 2.
<https://doi.org/10.17632/9xyvy2njj3.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: Repurposed Electric Vehicle Battery Performance in Second-life
Electricity Grid Frequency Regulation Service.** White, C., Thompson, B. and
Swan, L., Dalhousie University (2020). Mendeley Data, version 1.
<https://doi.org/10.17632/sbh8pnpnmn.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**A Dataset for Large Prismatic Lithium-Ion Battery Cells (CALB L148N58A):
Comprehensive Characterization and Real-World Driving Cycles.** Fasolato, S.,
Blasuttigh, N., Galuppini, G. and Raimondo, D. (2025). Mendeley Data, version
2. <https://doi.org/10.17632/ycx459r5c3.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the processed
data is used.

**Lithium-ion Battery OCV and Dynamic Test Data of a LiFePO4 cylindrical
cell.** de Souza, A.K. (2021). Mendeley Data, version 1.
<https://doi.org/10.17632/p8kf893yv3.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Comparison of Capacity fade for the constant current and WLTC drive cycle
discharge modes for commercial LiFeYPO4 cells used in xEV vehicles.** Sadil,
J. and Kekula, F. (2022). Mendeley Data, version 1.
<https://doi.org/10.17632/47v5zdg4tw.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Battery dagradation dataset (ternary lithium batteries and the LiFePO4
batteries under single and mixed drive cycle test).** Wang, Q. and Ye, M.
(2022). Mendeley Data, version 2. <https://doi.org/10.17632/rnvb47fp4t.2>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
readme asks that the paper "Deep convolutional neural network based
closed-loop SOC estimation for lithium-ion batteries in hierarchical
scenarios" be cited as well.

**Battery Test Data (LiFePO4 18650 Rechargeable Cell 3.3V 1100 mAh, Panasonic
NCR18650B 3400mAh, Murata VTC6 18650 3000mAh 15A).** Shrivastava, P. and Tey,
K.S., University of Malaya (2022). Mendeley Data, version 1.
<https://doi.org/10.17632/29kw38kzwj.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The description
asks that the authors' papers be cited (Shrivastava, P. et al., *Journal of
Energy Storage* 2022; *IEEE Transactions on Vehicular Technology* 2021).

**Impact of cooling methods on ageing in LIB cells.** Trandem, C. and
MacDonald, C. (2021). Mendeley Data, version 2.
<https://doi.org/10.17632/p98wcs3g4b.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**P45B 1s4p Battery Module Measurement.** Plzák, M., Berta, Š., Ürge, A. and
Baťa, M. (2026). Zenodo. <https://doi.org/10.5281/zenodo.18405243>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme
asks for the citation "Electro-Thermal Measurements of a 1s4p Molicel
INR21700-P45B Battery Module", Zenodo.

**Stationary energy storage battery pack: CCCV and drive cycle data.** Gray,
R., Tremlett, J., Chappell, E. and Vagg, C. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.20816912>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Experimental Characterization Data for Battery Modules with
Parallel-Connected Cells across Diverse Module-Level State of Health and
Cell-to-Cell Variations.** Zhou, Q., Stephens, D. and Sun, J. (2026). Mendeley
Data, version 2. <https://doi.org/10.17632/ssrgfmb8vw.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors ask
that the data descriptor be cited: arXiv:2604.16769,
<https://doi.org/10.48550/arXiv.2604.16769>.

**Full factorial design of experiments dataset for parallel-connected
lithium-ion cells imbalanced performance investigation.** Piombo, G.,
Fasolato, S., Heymer, R., Hidalgo, M.F., Faraji Niri, M., Raimondo, D.M.,
Marco, J. and Onori, S. (2024). Mendeley Data, version 2.
<https://doi.org/10.17632/zh58byr53c.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the processed
data is used.

**Aging records and electrode SEM images of LG INR18650 MJ1 cells under
two-stage fast charging.** Kim, D., Kim, D., Ha, J., Seo, H. and Lee, Y.K.
(2026). Mendeley Data, version 1. <https://doi.org/10.17632/75dyz5mt6d.1>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
SEM images are not used.

**LiFePO4 two-cell series pack: pulsed charge/discharge, relaxation and
reference tests at five ambient temperatures.** Ruffa, F. and De Capua, C.
(2026). Zenodo, version 1.0. <https://doi.org/10.5281/zenodo.23372521>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
readme asks that the peer-reviewed article be cited as well once it is linked
on the record. The code is not used.

**Detection of the knee point in lithium-ion battery.** Kim, H., Kim, I., Kim,
M. and Choi, J.W. (2025). Mendeley Data, version 4.
<https://doi.org/10.17632/zn82y35zr8.4>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Experimental early-stage ageing dataset of commercial 18650 NMC lithium-ion
cells subjected to four fast-charging protocols.** Quilici, F.G., Scarpelli,
C., Cademartori, D., Lagnoni, M., Lutzemberger, G., Carpanese, M.P. and
Bertei, A. (2026). Mendeley Data, version 3.
<https://doi.org/10.17632/y328pbyvy4.3>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme asks
that Lagnoni, M. et al., *Advanced Science* (2026),
<https://doi.org/10.1002/advs.75306>, be cited as well.

**Dataset of multi-dimensional electrical performance for large-capacity
mining power lithium-ion batteries at early calendar aging under coupled
temperature and soc conditions.** Feng, J. (2026). Mendeley Data, version 3.
<https://doi.org/10.17632/dhr726bk6z.3>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Low-Temperature Performance of Six Commercial Layered-Oxide Hard-Carbon
Sodium-Ion Batteries.** Siebert, C., Schütte, M., Heimes, L., Quade, K. and
Sauer, D.U., RWTH Aachen University (2026). Mendeley Data, version 1.
<https://doi.org/10.17632/shn72p2y8t.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset for: A Multi-Agent AI Framework for Explainable Battery System
Maintenance.** Qu, J. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.20094787>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The record asks
that Qu, J., Wang, Y., Fu, Y. et al., "A multi-agent AI framework for
explainable battery system maintenance", *Cell Reports Physical Science* 7(6)
(2026), be cited as well. Two of the eight months are used.

**eVTOL Battery Dataset.** Bills, A., Viswanathan, V., Sripad, S., Frank, E.,
Charles, D. and Fredericks, W.L., Carnegie Mellon University (2023). KiltHub,
version 3. <https://doi.org/10.1184/R1/14226830.v3>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Energy Storage Power Station Lithium-Ion Battery Real-World Operation
Dataset.** Idea, S. (2026). Zenodo. <https://doi.org/10.5281/zenodo.18471156>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Field Telemetry Dataset for Data-Driven Resilience Assessment and
Outage-Aware Energy Management of PV-Battery Systems under Contrasting
Supply-Scarcity Regimes.** Lin, O.Z., Štěpanec, L., Juchelková, D. and Aye,
H.Y.A. (2026). Zenodo, version 1. <https://doi.org/10.5281/zenodo.24679133>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**OpenCEM: Multimodal photovoltaic and battery microgrid dataset with context
records and sky imagery.** Bartels, T.S., Wu, R., Lu, X., Chen, Y., Lu, Y.,
Xia, F., Yang, H., Chen, Y. and Li, T. (2026). Zenodo, version 1.0.0.
<https://doi.org/10.5281/zenodo.21436223>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is
licensed under CC BY 4.0 (the code, under MIT, is not used). The sky images
are not used.

**Select data from the NextGen energy storage trial in the ACT, Australia.**
Sturmberg, B. and Shaw, M., Australian National University (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14885589>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Described in
<https://doi.org/10.1145/3307772.3331017>.

**SIT Battery Data (SIT Large-Format LiFePO4 Battery Degradation Dataset, 50
Ah Prismatic Cells).** Ponnambalam, K., Bala Krishnan, S., Sharma, A., Lee,
S.S. and Soh, C.B., Singapore Institute of Technology (2026). figshare,
version 4. <https://doi.org/10.25447/sit.32101523.v4>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Six of the 22 cells
are used.

**Lithium-ion battery pack cycling dataset with CC-CV charging and
WLTP/constant discharge profiles.** de la Vega Hernández, J., Ortega Redondo,
J.A. and Riba Ruiz, J.-R. (2025). CORA.Repositori de Dades de Recerca, version
3. <https://doi.org/10.34810/data2395>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Lithium-Ion Battery Drive Cycle Dataset.** Yao, J., Technische Universität
Berlin (2024). DepositOnce. <https://doi.org/10.14279/depositonce-21133>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
readme asks that it be cited; related paper: Yao, J. and Kowal, J., *Journal
of Energy Storage* 107, 114888 (2025),
<https://doi.org/10.1016/j.est.2024.114888>.

**Lithium-Ion Battery Internal Temperature Dataset.** Yao, J., Droese, D. and
Kowal, J., Technische Universität Berlin (2026). DepositOnce.
<https://doi.org/10.14279/depositonce-25110>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**NMC, NCA, and LFP Cells Degradation Under Randomized Current Profiles.**
Heydarzadeh, M. and Toivola, T., Turku University of Applied Sciences (2024).
Fairdata (Etsin).
<https://doi.org/10.23729/b07462e8-9e31-428c-bdd5-deb1890c608b>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the raw
data archive could be downloaded; the record's documentation was not
available.

**Design of Experiments for Cyclic Aging of LFP 18650 Cells: Impact of
Charge/Discharge C-Rates, Depth of Discharge, and Temperature on Battery
Degradation.** Rzepka, F., Technische Universität Berlin (2025). DepositOnce.
<https://doi.org/10.14279/depositonce-24800>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The cyber-physical datasets of the collection `real_add_v5_cps`
(2026-12-21) that are licensed CC BY 4.0 follow; its CC0 datasets are
under "Credit requested, not required".

**MetSuperCap state-of-health database: INRIM Brand1 1 F, 10 F, 25 F and 400 F
cells aged at 65 °C (52 records).** Zucca, M., Hassanzadeh, M., Conti, O.,
Pogliano, U. and Giusio, V., INRIM (2026). Zenodo, community "Metrology for
static and dynamic characterization of supercapacitors", EURAMET project
23IND04 MetSuperCap.
<https://zenodo.org/communities/metrology-for-static-and-dynamic-characterization-of-supercapacitors>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each
record has its own DOI (10.5281/zenodo.<record>); the record numbers are
listed in README.md. Impedance spectra are not used.

**MetSuperCap temperature and float-ageing records (40 records).** MetSuperCap
consortium: INRIM (Zucca, M., Hassanzadeh, M., Conti, O., Pogliano, U.,
Giusio, V.); University of Twente (Getiren Sevinç, B., Venugopal, P.,
Rietveld, G.); CMI (Kučera, J., Bartová, L., Medina Rodriguez, A.L.,
Kozhukhar, I.); RISE (Bhattacharjya, D., Chakraborty, A., Fast, L., Casanova
Vasco, C.D.) (2026). Zenodo, same community, EURAMET project 23IND04
MetSuperCap.
<https://zenodo.org/communities/metrology-for-static-and-dynamic-characterization-of-supercapacitors>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each
record has its own DOI (10.5281/zenodo.<record>); the record numbers are
listed in README.md.

**Study of Accelerated Ageing Effects on Hybrid Supercapacitors Under
Different Fast-Charging Strategies.** Patrizi, G. (2025). figshare, version 2.
<https://doi.org/10.6084/m9.figshare.29153561>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The record asks
that Patrizi, G., Canzanella, F., Corti, F., Laschi, M., Lozito, G., Vangi,
D., Reatti, A. and Ciani, L., *IEEE Transactions on Instrumentation and
Measurement* 74 (2025), <https://doi.org/10.1109/TIM.2025.3577838>, be cited.

**Laboratory records of line-to-line and three-phase faults at a 60 kVA
grid-following converter behind a Dy11 transformer.** Ventura, J., Hrdina, J.,
Návrat, A., Stodola, M., Eid, A., Sanchez-Acevedo, S. and Montoya, F.G.
(2026). Zenodo. <https://doi.org/10.5281/zenodo.24424837>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data of
arXiv:2509.10044.

**Sensor-Based Operational Dataset of Main Ship Machinery (ARC Gloria).**
Llamas Reinoso, J., Martinez-Santos, J.C. and Puertas, E. (2026). Zenodo,
version 1.0.0. <https://doi.org/10.5281/zenodo.18330661>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for "Tracking aircraft engine EGT margin across maintenance events with
geometry and finite-dimensional memory".** Shen, L. and Li, Y.-F. (2026).
Zenodo, version 1.0. <https://doi.org/10.5281/zenodo.25364071>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
observations are used, not the EGT-margin labels.

**Multisensor and Exhaust Gas Emissions Dataset for a Spark-Ignition Engine
under Different Operating and Thermal Conditions.** Garcia-Basurto, A.,
Elvira-Ortiz, D.A., Manríquez-Padilla, C.G., Perez-Cruz, A. and
Saucedo-Dorantes, J.J. (2026). Zenodo, version 1.0.0.
<https://doi.org/10.5281/zenodo.25134796>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**In-Cylinder Pressure, Knock Sensor Signal and Diesel Injection Timing Signal
for Diesel-CNG Dual Fuel Engine with various Fuel Ratios at 0.7 Equivalence
Ratio.** Mukhsin, M. (2021). Mendeley Data, V1.
<https://doi.org/10.17632/2yvx7f9yfm.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Agricultural Load Cycles: Tractor Mission Profiles From Recorded Gnss and
Can Bus Data.** Götz, K. (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14619787>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**An experimental data set for the SHM of a substructure of an engine fan
blade from the MORPHO project.** Paunikar, S., Galanopoulos, G. and Rébillat,
M. (the ReadMe adds Letellier, Monteiro, Zarouchas, Krenz, Wirth, Waris,
Touze, Pantelelis, Loutas and Mechbal) (2025). Zenodo.
<https://doi.org/10.5281/zenodo.14627730>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Funded by H2020
MORPHO, grant agreement 101006854. Only actuator 1 of the guided-wave data is
used.

**Multifunctional Bondline Cracked Lap Shear Crack Growth Test Data of a
Multifunctional Disbond Arrest Feature with Embedded Fibre Bragg Grating
Sensor Tested at Ultimate Load 01, Limit Load 01 and Limit Load 02 (three
records).** Steinmetz, J. and von der Heide, C., TU Braunschweig (2025).
Zenodo, version 1.0.0. <https://doi.org/10.5281/zenodo.16794593>,
<https://doi.org/10.5281/zenodo.16780390>,
<https://doi.org/10.5281/zenodo.16793215>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DFG project
401136681. The readme cites *Functional Compliance of Multifunctional
Bondlines with Disbond Arrest and Health Monitoring Features for Safe and
Efficient Composite Joints* (Springer, 2025),
<https://doi.org/10.1007/978-3-031-72422-0>. The camera images are not used.

**Raw data for fatigue dataset for carbon fibre-reinforced polymers under uni-
and multiaxial loads with varying biaxiality and stress ratios. Part 1:
Proportional multiaxial loads.** Möller, M., TH Köln (2022). Mendeley Data,
V1. <https://doi.org/10.17632/jpk2t755vg.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Multi-Sensor Tool Wear End Milling (MSTW EndMill) Dataset.** Sayyad, S.,
Kumar, S. and Bongale, A. (2026). figshare, version 2.
<https://doi.org/10.6084/m9.figshare.31801795>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 150 of the 848
recordings are used, 6 per tool.

**Tool wear in drilling of Inconel 718 plates.** Artabe Zamalloa, A.,
Polvorosa, R., Fernández Valdivieso, A. and Ponce Vanegas, F. (2026). DIPC
Dataverse, version 1.0. <https://doi.org/10.82518/TTACDO>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Related
publication: Ponce-Vanegas, F., Artabe, A., Polvorosa, R., Espina-Navarro, R.,
Fernández, A. and López de Lacalle, N., "A Bayesian state-space model for tool
wear estimation in drilling of Inconel 718", preprint
<http://hdl.handle.net/20.500.11824/2149>. The data is published with the
permission of ITP Aero.

**Peripheral end milling of thin-walled Ti6Al4V alloy: a multi-sensor dataset
for process modelling and condition monitoring studies.** Nair, V.S.,
Krishnasamy, R., Saravanamurugan, S., Krishnakumar, P. and Hussain, M.F.
(2026). Zenodo, version 1.0.0. <https://doi.org/10.5281/zenodo.24503092>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Turning Dataset for Chatter Diagnosis Using Machine Learning.** Khasawneh,
F.A., Otto, A. and Yesilli, M.C. (2019). Mendeley Data, V1.
<https://doi.org/10.17632/hvm4wh3jzx.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The description
asks that Yesilli, Khasawneh and Otto, arXiv:1905.08671 and arXiv:1905.01982
(2019), be cited. Only the raw time series are used.

**Open multimodal dataset for rolling bearing degradation.** Doseděl, M.,
Hnidka, J. and Havránek, Z., CEITEC Brno University of Technology (2026). EOSC
CZ Data Repository, version 1.2.0 (<https://doi.org/10.48700/r9msd-3cg43>).
<https://doi.org/10.48700/m1qyd-htm14>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme asks
that the dataset and the data article "A multimodal run-to-failure dataset for
rolling bearing degradation" (*Data in Brief*, submitted) be cited. Four tests
are used whole; of the other 41, the acoustic emission log and 8 vibration
records each.

**Gear wear run-to-failure dataset.** Feng, K., Borghesani, P., Chang, H.,
Chin, Z.Y., Peng, Z. and Smith, W., UNSW Sydney (2021). Mendeley Data, V2.
<https://doi.org/10.17632/p2yryg9k6z.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme asks to
consider citing Feng et al., *MSSP* 150 (2021) 107258; Chin et al., *MSSP* 146
(2021) 107070; Chang et al., *Wear* 484-485 (2021) 203724; Feng et al., *MSSP*
165 (2022) 108319.

**Run-to-failure vibration dataset of self-aligning double-row ball bearings –
PART 2.** Gabrielli, A., Arpa, L., Battarra, M. and Mucchi, E., University of
Ferrara (2024). Mendeley Data, V2. <https://doi.org/10.17632/zz8hpyx939.2>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
readme refers to Gabrielli, A., Battarra, M., Mucchi, E. and Dalpiaz, G.,
"Physics-based prognostics of rolling-element bearings: the Equivalent Damaged
Volume algorithm", *MSSP* (2024); that article (not the data) is CC BY-NC-ND
4.0.

**Run-to-failure vibration dataset of a three-stages planetary gearbox – PART
1, 2 and 3.** Passadore, C., Cristofori, G., Battarra, M. and Mucchi, E.,
University of Ferrara (2025). Mendeley Data, V1.
<https://doi.org/10.17632/3n94byb6fk.1>,
<https://doi.org/10.17632/w76ff4r2jh.1>,
<https://doi.org/10.17632/4kbmt4ht46.1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Every fourth
operating hour of the 1,006 hours is used.

**Journal Bearing Fault Detection in a Vertical Motor-Pump Testbed.** Jung, W.
(2026). Mendeley Data, V1. <https://doi.org/10.17632/x2hrn4vfrt.1>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two datasets of the collection `real_add_v6_drone_welding` (2026-12-22):

**euROBIN Nancy Competition Flight Dataset.** Suarez, A., Pozas-Guerra, J. and
Ollero, A., University of Seville (2025). Zenodo, version 2025.03.
<https://doi.org/10.5281/zenodo.14978353>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cut to the flight
time and put on an even 0.1 s grid.

**Tandem-GMAW: advanced pulsed and short-circuiting process mode experimental
data.** Chaurasia, P.K., Fabry, Ç., Pittner, A. and Rethmeier, M. (2026).
Zenodo, version v2.0.0. <https://doi.org/10.5281/zenodo.21824586>. Licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the
arc current and voltage are used, in pieces.

## Credit requested, not required

**Mesa del Sol microgrid.** Bashir, A., Leap, C., Blumenthal, A. et al.
(2023). Power, voltage, frequency and temperature dataset from Mesa Del Sol
microgrid. Dryad. <https://doi.org/10.5061/dryad.fqz612jzb>. Public domain
([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).

**Tennessee Eastman Process simulation data.** Rieth, C.A., Amsel, B.D.,
Tran, R. and Cook, M.B. (2017). Additional Tennessee Eastman Process
Simulation Data for Anomaly Detection Evaluation. Harvard Dataverse.
<https://doi.org/10.7910/DVN/6C3JR1>. Dedicated to the public domain. Use of
the data does not imply endorsement by Pacific Science & Engineering Group,
Inc. or the authors.

**CNC Mill Tool Wear.** Sun, S. (2018), from the System-level Manufacturing
and Automation Research Testbed (SMART) at the University of Michigan. Kaggle.
<https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill>.
Public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).

**Vibration Data from Rolling Mill.** Duss, L. (2025), sensors by SOMAR SA.
Kaggle.
<https://www.kaggle.com/datasets/lukaszduss/vibration-data-from-rolling-mill>.
Public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).

**Quality Prediction in a Mining Process** (flotation plant). Magalhães
Oliveira, E. (2017). Kaggle.
<https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process>.
Public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)).

**Solar Power Data for Integration Studies.** National Renewable Energy
Laboratory (NREL), operated by Alliance for Sustainable Energy, LLC, for the
U.S. Department of Energy. <https://www.nrel.gov/grid/solar-power-data.html>.
The data is provided "as is", without warranty. The 137-plant subset is that
of Lai, G., Chang, W.-C., Yang, Y. and Liu, H., "Modeling Long- and
Short-Term Temporal Patterns with Deep Neural Networks", *SIGIR* 2018, as
prepared for GIFT-Eval (Aksu, T. et al., arXiv:2410.10393).

**Out-of-phase fatigue - CFRP with acoustic signals data.** Duda, S. (2025).
Zenodo. <https://doi.org/10.5281/zenodo.17963959>. Dedicated to the public
domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/);
no credit is required, a citation is polite. Funded by the Polish National
Science Centre, grant 2021/41/N/ST8/03365. The acoustic emission databases
are not used.

**Raw data, python scripts and analysed data used for investigating energy
dissipation for a methodology to fatigue master curves.** Stikkelorum, S., TU
Delft (2019). 4TU.ResearchData.
<https://doi.org/10.4121/uuid:2b9a6683-fc9f-46c7-91d1-b03a30571402>. Dedicated
to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); no credit is
required, a citation is polite. Only the machine logs of 13 coupons are used,
not the acoustic emission or the images.

**Data underlying the master thesis: A Viscoelastic Analysis Approach to the
Energy Dissipation in Fatigue of Fibre Reinforced Polymer Composites.** Krieg,
L., TU Delft (2025). 4TU.ResearchData.
<https://doi.org/10.4121/8b067ae3-3c68-4fa5-bb2e-2a339927dd3a>. Dedicated to
the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); no credit is
required, a citation is polite. Only the 21 raw fatigue logs are used.

**UiA Accelerated Life Time Bearing Test Rig – Test 1, 250 rpm.** Klausen, A.,
University of Agder (2020). DataverseNO, V2.1.
<https://doi.org/10.18710/BG1QNG>. Dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); no credit is
required, a citation is polite. The readme asks that Klausen et al.,
*Modeling, Identification and Control* 38(3) (2017),
<https://doi.org/10.4173/mic.2017.3.4>, and *IFAC-PapersOnLine* 50(1) (2017),
<https://doi.org/10.1016/j.ifacol.2017.08.2262>, be cited.

**UiA Accelerated Life Time Bearing Test Rig – Test 3, Variable speed around
50rpm.** Klausen, A., University of Agder (2021). DataverseNO, V1.1.
<https://doi.org/10.18710/NZJOIS>. Dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); no credit is
required, a citation is polite. The readme asks that Klausen et al.,
*Mechanical Systems and Signal Processing* 139 (2020),
<https://doi.org/10.1016/j.ymssp.2019.106422>, be cited. Every third file is
used.

## Validation only, not trained on

These recordings are used only in the validation sets of BasinNext
(`data/05_benchmarks/val_add_v3` and `val_add_v4`; see README.md,
"Validation sources of BasinNext, added on 2026-12-16"). No model is
trained on them, so a model card does not need these lines. They are needed
when the validation sets, or anything else holding pieces of these
recordings, is published, and they are good practice in a report that names
results on them. The validation cases are pieces cut from the recordings,
some of them resampled; this sentence is the indication of changes.

| Name in the validation sets | Dataset | From | Licence | In |
|---|---|---|---|---|
| `kios_m300` | Drone onboard multi-modal sensor dataset (KIOS) | Zenodo 13682870 | CC BY 4.0 | `val_add_v3`, `val_add_v4` |
| `kios_m300_vo` | Drone sensors with visual odometry (KIOS) | Zenodo 15089283 | CC BY 4.0 | `val_add_v3`, `val_add_v4` |
| `cmu_vtol` | Package delivery VTOL drone (Carnegie Mellon University) | KiltHub 21997787 | CC BY 4.0 | `val_add_v3`, `val_add_v4` |
| `cmu_m100` | Package delivery quadcopter (Carnegie Mellon University) | KiltHub 12683453 | CC BY 4.0 | `val_add_v3`, `val_add_v4` |
| `surge_transistors` | Surge-current tests of modern power transistors | Zenodo 14024651 | CC BY 4.0 | `val_add_v4` |
| `gan_dpt_s50` | GaN double-pulse calibration captures | Zenodo 23397156 | CC BY 4.0 (data) | `val_add_v4`, `val_add_v5` |
| `alfa` | ALFA: UAV fault and anomaly detection (Carnegie Mellon University) | KiltHub 12707963 | CC BY 4.0 | `val_add_v5` |

`val_add_v5` holds every case of `val_add_v4`, plus `alfa`.

**ALFA: A Dataset for UAV Fault and Anomaly Detection.** Keipour, A.,
Mousaei, M. and Scherer, S., Carnegie Mellon University (2020). KiltHub,
version 1. <https://doi.org/10.1184/R1/12707963.v1>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Drone onboard multi-modal sensor dataset for complex outdoor scenarios.**
Grigoriou, Y., Souli, N., Kardaras, P. and Kolios, P. (2024). Zenodo,
version 1. <https://doi.org/10.5281/zenodo.13682870>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Drone onboard multi-modal sensor and feature-based visual odometry dataset
for complex outdoor scenarios.** Grigoriou, Y., Souli, N. and Kolios, P.
(2025). Zenodo, version 1. <https://doi.org/10.5281/zenodo.15089283>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data Collected with Package Delivery VTOL Drone.** Booker, M., Singh, H.,
Umasankar, N., Patadia, U., Sudhakar, T., Geng, J. and Scherer, S., Carnegie
Mellon University (2023). KiltHub. <https://doi.org/10.1184/R1/21997787>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data Collected with Package Delivery Quadcopter Drone.** Rodrigues, T.A.,
Patrikar, J., Choudhry, A., Feldgoise, J., Arcot, V., Gahlaut, A., Lau, S.,
Moon, B., Wagner, B., Matthews, H.S., Scherer, S. and Samaras, C., Carnegie
Mellon University (2021). KiltHub. <https://doi.org/10.1184/R1/12683453>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Datasets of paper titled "A Comparative Evaluation of the Surge Current
Robustness of Modern Power Transistors".** Kampitsis, G. and Moraitis, T.
(2024). Zenodo. <https://doi.org/10.5281/zenodo.14024651>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data and code for Operando Self-Sensing of Charge-Trapping Fatigue in
Gallium Nitride-Driven Robotic Joints.** Chen, S., Zhang, Q. and Zhang, P.
(2026). Zenodo. <https://doi.org/10.5281/zenodo.23397156>. The data is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
(the code, under MIT, is not used). Paper: "Operando Self-Sensing of
Charge-Trapping Fatigue in Gallium Nitride-Driven Robotic Joints". Only the
calibration waveforms are used, with every 50th point kept.

## Operational sensor benchmark, not trained on

These recordings form the operational sensor benchmark of stage 17
(`data/05_benchmarks/OPS_processed`; see README.md, "Operational sensor
benchmark, added on 2026-12-20"). No model is trained on them, so a model
card does not need these lines. They are needed when the benchmark's cases
are published, and they belong in any report that names results on them
(`docs/benchmark_results/BASIN_TINY_BENCHMARK.md`, section 2, and
`OPERATIONAL_BENCHMARK.md`). The cases are pieces cut from the recordings,
some averaged or resampled as the readers in `src/17_operational_benchmark`
describe; this sentence is the indication of changes.

| Name in the benchmark | Dataset | From | Licence |
|---|---|---|---|
| `sanji_spindle` | Spindle vibration and current signals of a CNC vertical machining centre | Zenodo 21608174 | CC BY 4.0 |
| `emco_turning` | Industrial CNC machining dataset (turning) | Zenodo 25184961 | CC BY 4.0 |
| `reamed_bores` | Process and quality data for reamed bores in C45 steel | Zenodo 23216364 | CC BY 4.0 |
| `skf_grinder` | Process and condition monitoring data of a bearing ring grinder | SND, doi:10.5878/331q-3p13 | CC BY 4.0 |
| `qit_ti_milling` | Milling dataset (QIT-CEMC) | figshare 27323346 | CC BY 4.0 |
| `kit_gas_turbine` | Micro gas turbine experiments (KIT) | RADAR4KIT, doi:10.35097/sljiahifxvfdkmec | CC BY 4.0 |
| `cira_pumps` | Centrifugal pump dataset | Zenodo 18479728 | CC BY 4.0 |
| `kaplan_hydro` | Hydropower turbine friction monitoring | SND, doi:10.5878/4q73-hp36 | CC BY 4.0 |
| `kassel_motor_bench` | Monitoring of a motor test bench (University of Kassel) | DaKS, doi:10.48662/daks-13 | CC BY 4.0 |
| `planetary_gearbox` | Accelerated degradation of a two-stage planetary gearbox | Zenodo 24981437 | CC BY 4.0 |
| `rotor_bar_fatigue` | Rotor bar breakage from a fatigue test (University of Cambridge) | Apollo, doi:10.17863/CAM.45157 | CC BY 4.0 |
| `reprise_actuator` | Endurance of a BLDC motor for aerospace (REPRISE project) | Mendeley, doi:10.17632/m58bdhy2df.2 | CC BY 4.0 |
| `ebike_pack` | Real-road cell-level data of a 13S4P e-bike battery pack | Zenodo 24138446 | CC BY 4.0 |
| `rise_second_life` | Reused batteries in new applications (RISE) | Zenodo 17287096 | CC BY 4.0 |
| `rwth_home_storage` | Multi-year field measurements of home storage systems | Zenodo 12091223 | CC BY 4.0 |
| `lbnl_building59` | Three-year operational data of an office building (LBNL Building 59) | Dryad, doi:10.7941/D1N33Q | CC0 1.0 |

**Spindle Vibration and Current signals collected from CNC VMC using Low
Cost DAQ.** Rizwan, M. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.21608174>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Industrial CNC Machining Dataset with Audio Recordings, Spindle Speed,
Drive Torque, Electrical Power, and Part Geometry.** Kajmakovic, A. and
Werner, J. (2026). Zenodo. <https://doi.org/10.5281/zenodo.25184961>.
Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The audio recordings are not used.

**Process and Quality Data for Reamed Bores in C45 Steel** (version 1).
Müller, B., Unsin, S. and Schirmeier, F. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.23216364>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Dataset Concerning the Process Monitoring and Condition Monitoring Data of
a Bearing Ring Grinder** (version 2). Ahmer, M., AB SKF and Luleå University
of Technology (2023). Swedish National Data Service (SND).
<https://doi.org/10.5878/331q-3p13>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Milling dataset (QIT-CEMC).** Wang, W. (2024). figshare.
<https://doi.org/10.6084/m9.figshare.27323346>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Experimental Data for the Paper "Knowledge-Guided Learning of Temporal
Dynamics and its Application to Gas Turbines".** Bielski, P. and Kottonau,
D. (2024). Karlsruhe Institute of Technology, RADAR4KIT.
<https://doi.org/10.35097/sljiahifxvfdkmec>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Centrifugal Pump Dataset.** Martone, A. and Zazzaro, G. (2026). Zenodo.
<https://doi.org/10.5281/zenodo.18479728>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Hydropower Turbine Friction Monitoring Dataset** (version 1). Sandström,
L.-J., Berglund, K., Marklund, P. and Simmons, G.F. (2025). Swedish National
Data Service (SND). <https://doi.org/10.5878/4q73-hp36>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Multivariate Heterogeneous Time Series Data for Machine-Learning-Supported
Monitoring of a Motor Test Bench.** Botache, D. (2022). Universität Kassel,
DaKS. <https://doi.org/10.48662/daks-13>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The readme also
asks for the paper: Botache, D. et al., ACSOS 2021,
<https://doi.org/10.1109/ACSOS52086.2021.00031>.

**Accelerated Degradation Vibration Dataset of a Two-Stage Planetary Gearbox
Under Variable Speed and Torque Conditions.** Ismail, H. and Gardner, M.
(2026). Zenodo. <https://doi.org/10.5281/zenodo.24981437>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Rotor bar breakage data obtained from fatigue test.** Climente Alarcón, V.
and Riera-Guasp, M. (2019). Apollo, University of Cambridge.
<https://doi.org/10.17863/CAM.45157>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: First endurance activity of a Brushless DC motor for aerospace
applications – REPRISE project.** Mazzoleni, M. et al. (2019). Mendeley
Data, version 2. <https://doi.org/10.17632/m58bdhy2df.2>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Real-road cell-level dataset of a 13S4P e-bike battery pack.** Nour, J.
(2026). Zenodo. <https://doi.org/10.5281/zenodo.24138446>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data-driven State-of-Health prediction for reused batteries in new
applications.** Fast, L., Scott, E., Casanova, C. and MoradiKouchi, A.
(2025). RISE Research Institutes of Sweden, Zenodo.
<https://doi.org/10.5281/zenodo.17287096>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data for: Multi-year field measurements of home storage systems and their
use in capacity estimation.** Figgener, J., Haberschusz, D., Wessels, O.,
Kairies, K.-P., Bors, J., van Ouwerkerk, J. and Sauer, D.U. (2024). Zenodo.
<https://doi.org/10.5281/zenodo.12091223>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Four of the 21
systems are used.

**A three-year building operational performance dataset for informing
energy efficiency.** Hong, T., Luo, N., Blum, D. and Wang, Z. (2022). Dryad.
<https://doi.org/10.7941/D1N33Q>. Public domain
([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)); no credit is
required, a citation is polite.

## Not used unless asked for

These sources are on disk and can be read, but are left out of a collection
by default, because their licence could stand in the way of publishing a
model under a permissive licence (see README.md). If they are used
(`--restricted-licences`), they need these credits, and ETT's and CWRU's
entries above apply too.

**Electric Motor Temperature.** Kirchgässner, W., Wallscheid, O. and Böcker,
J., Paderborn University, LEA department (2021). Kaggle.
<https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>.
Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Production Plant Data for Condition Monitoring.** inIT, Technische
Hochschule Ostwestfalen-Lippe (2018). Kaggle.
<https://www.kaggle.com/datasets/inIT-OWL/production-plant-data-for-condition-monitoring>.
Licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
Described in von Birgelen, A., Buratti, D., Mager, J. and Niggemann, O.,
"Self-Organizing Maps for Anomaly Localization and Predictive Maintenance in
Cyber-Physical Production Systems", CIRP CMS 2018.
