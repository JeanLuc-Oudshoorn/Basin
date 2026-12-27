# Real datasets: may we train on them?

Checked on 2026-11-29. This report covers the real (recorded or simulated by
others) datasets that Basin used as benchmarks until now and that may become
training data: six sources in `data/00_public`, the eight sources of IND-Eval
that stage 12 downloads, and the Micromill caster data of stage 11.

For each source it says what the licence is, whether training on it is
allowed, what the licence asks in return, and which column the source itself
marks as the one to predict. The credit lines to publish are in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md).

This is a reading of the published licence texts, not legal advice. Before a
commercial release of a model trained on this data, have the two sources marked
"with care" below looked at by someone qualified.

## Summary

Fifteen of the sixteen sources can be used for training. Twelve of those ask
for credit, three ask for nothing. One of the fifteen (ETT) comes with a limit
on what may be published afterwards. One source (SKAB) has a licence written
for software, whose effect on a trained model is unclear; it is the only one
this report advises leaving out.

| Source | Where | Licence | Train on it? | Credit required? |
|---|---|---|---|---|
| MetroPT-3 air compressor | `data/00_public`, IND-Eval | CC BY 4.0 | Yes | Yes |
| Kelmarsh ERA5 | `data/00_public` | CC BY 4.0 | Yes | Yes |
| ETTh1, ETTh2, ETTm1, ETTm2 | `data/00_public` | CC BY-ND 4.0 | Yes, with care | Yes |
| BATADAL 03 and 04 | `data/00_public` | CC BY 4.0 (stated on the website) | Yes | Yes |
| SKAB | `data/00_public` | GPL 3.0 (GitHub), AGPL 3.0 (Kaggle) | Advised against | Yes |
| Tennessee Eastman (Rieth et al.) | `data/00_public` | Public domain dedication | Yes | No (citation is polite) |
| 3W oil wells | IND-Eval | CC BY 4.0 | Yes | Yes |
| Electricity (370 meters) | IND-Eval | CC BY 4.0 | Yes | Yes |
| Mesa del Sol microgrid | IND-Eval | CC0 1.0 | Yes | No (citation requested) |
| NEATS drilling | IND-Eval | CC BY 4.0 | Yes | Yes |
| PRONTO multiphase flow | IND-Eval | CC BY 4.0 | Yes | Yes |
| Solar (NREL) | IND-Eval | US government work, no copyright in the US | Yes | No (citation requested) |
| Tablet compression | IND-Eval | CC BY 4.0 | Yes | Yes |
| Micromill continuous caster | stage 11 | CC BY 4.0 | Yes | Yes |
| Industrial boiler (added later) | `data/00_public` | CC BY 4.0 | Yes | Yes |
| Lithium-ion battery cycle life (added later) | `data/00_public` | CC BY 4.0 | Yes | Yes |
| Hydraulic test rig, UCI (added later) | `data/00_public` | CC BY 4.0 | Yes | Yes |
| Triaxial bearing vibration (added later) | `data/00_public` | CC BY 4.0 at the original publisher | Yes | Yes |
| NCM+NCA battery cycling (added later) | `data/00_public` | CC BY 4.0 | Yes | Yes |
| CWRU bearing data (added later) | `data/00_public` | CC BY-SA 4.0 (Kaggle copy) | Yes, with care | Yes |
| CNC mill tool wear (added later) | `data/00_public` | CC0 | Yes | No |
| IND-Eval as a compilation | stage 12 | Apache 2.0 | Yes | Yes (keep the notice) |

"Electricity" and "Solar" count once each; MetroPT-3 is the same recording in
both places.

## What the licences mean for training

**CC BY 4.0** allows any use, including commercial use and changing the data,
as long as credit is given. Training is a use. The credit duty applies when
the data, or a changed copy of it, is shared. Whether a trained model counts
as a changed copy of its training data is not settled in law. The cautious
and cheap course is to credit every source in the model card and in the
repository, which [ATTRIBUTIONS.md](ATTRIBUTIONS.md) does. If Basin's prepared
training tables are ever published, they must carry the same credits and say
that the data was changed.

**CC0 and public domain** (Mesa del Sol, Tennessee Eastman, NREL Solar) ask
for nothing. The depositors ask to be cited, and the Tennessee Eastman terms
forbid suggesting that its authors endorse your work.

**CC BY-ND 4.0** (ETT) allows any use, also commercial, but forbids sharing
changed versions of the data. Training on it inside the project is allowed.
Two consequences:

- Do not publish anything cut, resampled or normalised from ETT: no prepared
  tables, no patches, no windows. Keeping them on the project's own disks and
  the project's own Azure storage is not publishing.
- Whether a model trained on the data is itself a "changed version" is the
  same unsettled question as above, and here the answer matters more, because
  a changed version may not be shared at all. Most people read a forecasting
  model as not being a copy of its training series, and ETT is trained on
  widely. IND-Eval's authors read the licence the same way: they do not ship
  ETT or anything made from it, and state that local use is unrestricted.

**GPL 3.0 and AGPL 3.0** (SKAB) are software licences. The GitHub repository
states GPL 3.0 and the Kaggle copy states AGPL 3.0, so the source itself is
not consistent. Both allow any private use, so training is not forbidden. The
risk is afterwards: both require that works "based on" the licensed material
be released under the same licence when distributed, and nobody can say with
confidence whether a model trained on GPL data is such a work. If it were,
Basin's published weights would have to be GPL. SKAB is about 1 MB out of
many gigabytes, so leaving it out costs nothing. The alternative is to ask
the authors (Iurii Katser, Skoltech) for written permission.

## Notes per source

### `data/00_public`

**MetroPT-3** (`Metro_PT3_(AirCompressor).csv`). UCI Machine Learning
Repository, dataset 791. The page states CC BY 4.0, "sharing and adaptation
for any purpose".

**Kelmarsh** (`Kelmarsh_era5.csv`). This file is not turbine sensor data. It
is weather reanalysis (ERA5: wind, temperature, pressure, air density, hourly
since 2000) for the location of the wind farm, one of the files in the Zenodo
record "Kelmarsh wind farm data" by Cubico Sustainable Investments, released
as CC BY 4.0. The underlying ERA5 data is from the Copernicus Climate Change
Service, which also permits any use with credit. The turbine SCADA data in
the same Zenodo record has the same licence and is not in the repository.

**ETT** (`ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv`). The repository
zhouhaoyi/ETDataset carries the CC BY-ND 4.0 licence text. See above.

**BATADAL** (`BATADAL_dataset03.csv`, `BATADAL_dataset04.csv`). Simulated
data of a water network, made for a competition. There is no licence file
with the data. The page the files are downloaded from (batadal.net) states at
the bottom "This work is licensed under a Creative Commons Attribution 4.0
International License", next to "© BATADAL team. All rights reserved", and
asks that the competition paper be cited. This report reads the CC BY
statement as covering the datasets. It is less explicit than the others.

**SKAB** (`SKAB_anomaly-free.csv`, `SKAB_valve_1.csv`, `SKAB_valve_2.csv`).
See above.

**Tennessee Eastman** (`tennessee_eastman_process.zip`). The Kaggle copy by
Sergei Averkiev is a copy of the Harvard Dataverse deposit by Rieth, Amsel,
Tran and Cook (2017). Kaggle lists the licence as "Other (specified in
description)", and the description repeats the Dataverse user agreement: the
work is dedicated to the public domain, and may be copied, modified and
distributed "for any lawful purpose, without asking permission". The data is
simulated.

**Industrial boiler** (`industrial_boiler_dataset.csv`, added on
2026-11-29). Kaggle, uploaded by Nikita Manaenkov, listed as CC BY 4.0. Five
days of thirty sensors of a coal-fired boiler in a chemical plant, every 5
seconds. The page names no earlier publisher of the data, so the uploader's
licence is all there is to go on. No column is marked as the target and
there are no labels, although the description says 8.6% of the rows are
abnormal operation.

**Lithium-ion battery cycle life** (`Lithium-Ion Battery Cycle Life.csv`,
added on 2026-11-29). Kaggle, uploaded by "Solitary Seeker", listed as
CC BY 4.0. It is a prepared version of the Toyota Research Institute's
battery cycling data (Severson et al., 2019), which the uploader's
preparation code names as its source; credit both. One row is one
charge-discharge cycle of one of 140 cells. The quantity the source is
about, `cycle_life`, is one number per cell and not a series; of the series,
`QD` (discharge capacity) is the one that shows the cell wearing out. The
files with the first 50 and 100 cycles are the same cells and are not used.

**Hydraulic test rig** (`UCI_condition_monitoring_of_hydraulic_systems`,
added on 2026-11-29). UCI Machine Learning Repository, dataset 447; the page
states CC BY 4.0. It was first put in `data/05_benchmarks` as a possible
benchmark and was moved here to become training data instead, so it is no
longer a test of unseen data. Seventeen sensors of a test rig over 2,205
load cycles of 60 seconds. What the source marks to predict are condition
labels per cycle (`profile.txt`: cooler, valve, pump leakage, accumulator),
which are not series; no sensor is marked as a target.

**Triaxial bearing vibration** (`triaxal_bearing_healthy_*.csv`, added on
2026-12-01). The Kaggle copy is listed as CC BY-SA 4.0, but it names its
source: Kumar et al. on Mendeley Data, where the authors publish the data
as CC BY 4.0. The authors' licence is the one that counts, so there is no
share-alike duty; credit the authors. Vibration of an induction motor along
three axes, about 440 values a second. The two files on disk are the healthy
motor, with and without pulley. No column is a target.

**NCM+NCA battery cycling** (`Dataset_3_NCM_NCA_battery`, added on
2026-12-01). Zenodo record 6405084 by Zhu et al., CC BY 4.0. Nine cells
charged and discharged for about 200 days each, recorded every 5 to 30
seconds. The paper's target is the cell's capacity per cycle, which is not a
column. `control/V` and `control/mA` are what the cycler was told to do.

**CWRU bearing data** (`CWRU Bearing Dataset`, added on 2026-12-01). Ten
recordings of two accelerometers at 48,000 values a second, made by the
Bearing Data Center of Case Western Reserve University. The university
offers the files for download without stating a licence. The Kaggle copy by
"brjapon" is listed as CC BY-SA 4.0. Share-alike means: anything made from
the data that is published must carry the same licence. Training on it is
allowed. As with ETT, do not publish tables cut from it under another
licence, and whether a trained model counts as "made from the data" is the
same unsettled question as elsewhere in this report. It differs from SKAB in
two ways: CC BY-SA is a licence for data, not for software, and it is the
uploader's, not the rights holder's. The source's labels (fault location and
size) are in the file names only.

**CNC mill tool wear** (`university_of_michigan_milling`, added on
2026-12-01). Kaggle, uploaded by Sharon Sun, listed as CC0. Eighteen short
experiments of a CNC mill at the University of Michigan, ten readings a
second from the drives of three axes and the spindle. The source's targets
are per experiment (tool worn or not, inspection passed), not series;
`Machining_Process` labels the step of the program. The `Command` columns
are what the controller asks of the drives.

### Publishing the model under a permissive licence (decided 2026-12-02)

The model is to be published under a permissive licence. Two kinds of
licence could stand in the way, if a trained model counts as "made from" its
training data, which is not settled:

- **Share-alike (CC BY-SA):** what is made from the data must carry the same
  licence. A permissive licence is not the same licence.
- **No-derivatives (CC BY-ND):** what is made from the data may not be
  published at all.

Sources under these licences are therefore left out of a collection unless
`--restricted-licences` is given: ETT (CC BY-ND), the CWRU bearing data, the
electric motor test bench and the production-plant data (all CC BY-SA).
Collections `real_v2` to `real_v4`, and the sets built from them, still
contain ETT, and `real_v4` the CWRU data. A non-commercial licence
(CC BY-NC) would restrict everyone who uses the model, so such data is not
taken at all, and neither is data without a stated licence.

Attribution licences (CC BY, Apache) and public-domain data do not stand in
the way: they ask for the credits in [ATTRIBUTIONS.md](ATTRIBUTIONS.md).

### Datasets found on 2026-12-02

Searched on Kaggle, Zenodo, Mendeley Data and UCI for the topics of the
NASA benchmark and for whole industrial processes, and checked before use for: a licence that allows a
permissive release, real measurements (the description must not say
synthetic, simulated or generated), no NASA data (the benchmark), at most
2 GB, and series that really are series (the files were opened).

| Dataset | Where from | Licence | What it is | Target named by the source |
|---|---|---|---|---|
| Marine diesel engine faults | Zenodo 19857425 | CC BY 4.0 | test-bench engine, about 70 readings every 2 s, a reference run and 16 fault runs | none; `Anomaly State` is a label |
| Refinery compressor | Zenodo 14866092 | CC BY 4.0 | 25 sensors of a centrifugal compressor, every 15 min for a year | none |
| Gas turbine emissions | UCI 551 | CC BY 4.0 | 11 hourly readings of a power-plant gas turbine, 2011-2015 | `CO` and `NOX` (emissions); `TEY` (energy yield) in a sister dataset |
| Filter clogging | Kaggle, Prognostics @ HSE | CC BY 4.0 | 100 run-to-failure tests of filters, 10 readings a second | remaining life (`RUL`), a label; of the series, `Differential_pressure` |
| Rolling mill bearing | Kaggle, L. Duss | CC0 | vibration and temperature of a roll stand while a bearing wears out, every 2 s | none |
| CNC turning | Kaggle, CETIM | CC BY 4.0 | forces and vibration of 62 turned parts, two cuts each | normal/abnormal per part, a label |
| Car engine (OBD-II) | Kaggle, "Pedro" | CC BY 4.0 | 100 hours of driving of a 2012 Opel Corsa, every 1.2 s | none |
| PoliTO bearing endurance | Zenodo 3559553 | CC BY 4.0 | 223 hours of a damaged bearing, six acceleration channels at 51.2 kHz | none |
| Battery drive cycles | Mendeley, P. Kollmeyer | CC BY 4.0 | a Panasonic and an LG cell driven through car driving cycles | state of charge in the papers; not a column |
| Sodium-ion, zinc-ion, CALB and XJTU cells | Zenodo 19688272 (BatteryLife) | CC BY 4.0 | cells cycled to the end of life | cycle life per cell, a label |
| Iron ore flotation plant | Kaggle, E. Magalhães Oliveira | CC0 | half a year of a real flotation plant, 23 readings every 20 s | `% Silica Concentrate` (and `% Iron Concentrate`), hourly laboratory values |
| District heating substations | Zenodo 19496480 (PreDist) | CC BY 4.0 | 93 substations of a German utility, every 10 min, for years | none; faults are listed in separate files |
| Wind turbine SCADA | Zenodo 13284787 (CAICT) | CC BY 4.0 | two turbines, 26 readings every 7-10 s, scaled by the publisher | icing periods, in separate files |
| Splitting saw | Zenodo 6337356 | CC BY 4.0 | blade temperature, motor current and vibration of an industrial saw over ten months | none |
| Steel works energy | UCI 851 | CC BY 4.0 | electricity use of a steel works every 15 min for a year | `Usage_kWh` |
| Gas sensor array | UCI 322 | CC BY 4.0 | 16 chemical sensors in changing gas mixtures, two 12-hour runs | the gas concentrations, which are set by the experiment |
| Electric motor test bench | Kaggle, Paderborn University | CC BY-SA 4.0 | left out by default | rotor and stator temperatures, torque |
| Production plant | Kaggle, inIT-OWL | CC BY-SA 3.0 | left out by default | none |

Looked at and not taken:

- **Synthetic by their own description:** the marine engine set by "ziya07"
  and the spacecraft thruster firing tests on Kaggle; the automotive diesel
  engine set on Zenodo (18467559, a simulation model).
- **Synthetic by the look of the data:** "Wastewater Treatment" on Kaggle
  (drsayed). The description says real, but a tank temperature that moves
  0.7 °C every five minutes, a ratio that never changes and values cut off
  at round limits say otherwise.
- **Could not be told:** power transformer gas concentrations on Kaggle
  (3,000 files of exactly 420 smooth points each).
- **Licence:** SUBF bearing data (CC BY-NC-SA); the water pump sensor data
  (the original states no licence, only a copy claims CC0).
- **Looks like NASA data:** "Capacitor Aging Analysis Under Electrical
  Stress" on Kaggle.
- **Over 2 GB** (the limit at the time; see the next section): KAIST
  bearing run-to-failure (4.3 GB), i-CNC milling vibration (3 GB), the
  Bosch CNC machining data (3 GB), several battery sets.
- **Format:** the LCO battery ageing set on Zenodo (14914172), nested
  per-test structures that were not worth a reader.

Nothing usable was found for capacitors or composite materials outside
NASA's own data (composites were found later, see the next section).

The BatteryLife files are Python pickles, which can run code when loaded.
They are read with a loader that accepts lists, dictionaries, numbers and
two numpy names, and refuses everything else.

### Larger datasets, added on 2026-12-02

The limit on the download was raised from 2 GB to 10 GB. Same checks as
above; all are from Zenodo and under CC BY 4.0 (the KAIST bearing data is on
Mendeley Data, and was taken from an unchanged copy on Kaggle). Every one
was opened and plotted before it was added.

| Dataset | Where from | Download | What it is | Target named by the source |
|---|---|---|---|---|
| Paper insulation, partial discharge | Zenodo 23426113 | 0.14 GB of 7.1 | 32 specimens under 6.5 to 8 kV until breakdown; statistics of the discharge pulses about every 3 s | remaining life (`RUL`, `ScaleRUL`), labels; not read |
| Composite pressure vessels | Zenodo 20035410 | 3.2 GB | 10 fatigue tests of carbon-fibre vessels: two strains, pressure and temperature at 600 Hz | none; the pressure is applied by the test stand |
| End-mill wear | Zenodo 21845441 | 2.0 GB | three end mills on a desktop CNC router, two accelerometers at 64 kHz in blocks of 8,192 values | none (flank wear was measured once, at the end) |
| Arc welding | Zenodo 15497262 | 2.7 GB | current and voltage of every pulse of 136 weld seams | weld quality per seam (`label`), not read |
| MetroPT2 | Zenodo 7766691 | 2.9 GB | air compressor of a metro train, January to July 2022, once a second | none in the files |
| Aventa wind turbine | Zenodo 15700928 | 3.1 GB | a 6 kW research turbine, 9 readings once a second for 18 months | none |
| Grid battery storage | Zenodo 22947521 | 3.4 GB | 12 storage systems in daily use on the grid, per meter and battery string | none |
| Battery cells and packs | Zenodo 20132842 | 3.5 GB | 34 cells and 6 packs aged in the laboratory, and cells of a pack in the field | state of health per cycle, a label; not read |
| KAIST bearing run to failure | Mendeley 5hcdd3tdvb | 4.4 GB | 128 hours of a ball bearing until it fails: vibration at 25.6 kHz and two temperatures, 78 s every hour | none |
| Ferrosilicon production | Zenodo 7745622 | 6.0 GB | 18 days of a sieving machine: six vibration channels at 1 kHz, and process readings every 5 s | none |
| Fuel cell air system | Zenodo 3554978 | 2.6 GB | 500-hour endurance run of an air compressor and humidifier, about 85 readings once a second | none |
| Cryogenics plant | Zenodo 10709066 | 5.5 GB | 233 sensors of an accelerator's cryogenics plant in three periods of 62 hours | none (made for finding causes) |
| NMC pouch cells | Zenodo 19387650 | 8.0 GB | five ageing tests of 69 Ah pouch cells over months | none |
| Penmanshiel wind farm | Zenodo 16807304 | 7.5 GB | 14 turbines, 2016 to 2024, every 10 min; the sister farm of Kelmarsh | none |

Notes:

- **Not taken after a closer look: the NREL wind turbine gearbox data.** The
  data portal states CC BY 4.0, but the licence note in the dataset adds
  that the data may not be shared with others and that anything said about
  the laboratory beyond a credit needs its approval. That is more than an
  attribution licence asks.
- **Battery cells and packs:** the archives unpack to 75 GB, of which 73 GB
  are 16 files of whole packs in the field, of 4.6 GB each. Those cannot be
  read within the memory that is available and were removed; the cells of
  the field pack that the authors extracted are used. The files are Python
  pickles of pandas tables and are read with a loader that lets through
  only the names a table of numbers is built from.
- **Fuel cell air system:** two of the 38 workbooks (cycles 9 and 12) are
  damaged at the publisher: the checksums match Zenodo's and the files
  cannot be opened. The workbooks were converted once to parquet files
  (folder `converted`), because the project has no reader for Excel files.
- **Cryogenics plant:** 28 GB unpacked, a file per sensor with its own
  clock. Converted once to a table per period with one row per second
  (folder `converted`).
- **Penmanshiel:** 62 GB unpacked. The files of turbines 11 to 15 for 2023
  and 2024 are 3.6 to 3.8 GB each instead of 0.2 GB: the export starts over
  from 1 January about every four days, and all but one of the rows of a
  moment are empty. The reader keeps one row per moment, the one with the
  readings. For turbines 1 to 10, 2023 is in four files and 2024 is missing.
- **Arc welding:** the publisher cut the recording into its pulses and
  brought every pulse to 200 values, so the time between two values is not
  the same for every pulse.
- **Long recordings are thinned.** Of each of these datasets a fixed number
  of pieces is taken, evenly spread over the recording, so that one dataset
  gives a few thousand tables at most (the numbers are at the top of
  `real_data_tables.py`). Where a slow change over a machine's life matters
  (vessels, end mills, the KAIST bearing, the sieving machine), a second
  view with one row per cycle, block or second is added.

Still not found: real data on capacitors. The nearest is the paper
insulation above (electrical stress until breakdown); a set on DC-DC
converters with capacitor degradation (Zenodo 23719729) is simulated.

### Spacecraft telemetry and building meters, added on 2026-12-07

All four are measurements over time of machines in operation; none is data
about planets or other bodies.

Both were looked for in Salesforce's `lotsa_data` on Hugging Face. The
spacecraft telemetry is not in it (none of its 170 folders is NASA data); the
building meters are (`bdg-2_*`), but were taken from the publisher instead.

| Dataset | Where from | Licence | What it is | Target named by the source |
|---|---|---|---|---|
| SMAP and MSL telemetry | Kaggle, P. Fleith (the copy the publisher's repository points to) | permissive, with a doubt; see below | 82 telemetry channels of a NASA satellite and the Curiosity rover, with the commands sent | the telemetry value (first column) |
| ESA Anomaly Dataset | Zenodo 15237121 (11.6 GB) | CC BY 3.0 IGO | years of telemetry of three ESA satellites: 76 and about 100 channels per mission, each on its own clock | none; anomalies are labelled in separate files |
| OPSSAT-AD | Zenodo 15108715 | MIT (licence file in the record, which names the data); the record states CC BY 4.0 | magnetometer (three axes) and six photodiodes of ESA's OPS-SAT satellite, every 1 or 5 seconds, five months | none; anomaly labels per segment |
| Building Data Genome Project 2 | Zenodo 3887306, release v1.0 | CC BY 4.0 | hourly meters of 1,636 buildings in 2016 and 2017, and the weather of their 19 sites | none (the Kaggle competition predicted the meter readings) |

- **SMAP and MSL are not part of the NASA benchmark.** The benchmark of
  stage 14 is NASA's prognostics data (run-to-failure experiments). This is
  telemetry of two spacecraft in operation, published by NASA's Jet
  Propulsion Laboratory for anomaly detection (Hundman et al., 2018), and
  shares no data with it. The rule "no NASA data" of the earlier searches
  was there to protect the benchmark.
- **SMAP and MSL, licence.** The data itself carries no licence text. The
  publisher's repository (`khundman/telemanom`) is under a permissive
  licence of Caltech (the three BSD conditions: keep the copyright notice,
  no endorsement; its README shows an Apache 2.0 badge), and its README
  presents "this repo along with the linked data" as one release. The data
  was first on the publisher's own storage, which no longer answers; the
  README now sends readers to the Kaggle copy, which Kaggle lists as "Data
  files © Original Authors". This report reads the repository's licence as
  covering the data, as later papers do. It is the least explicit licence
  in the collection, next to BATADAL: before a commercial release, have it
  looked at or ask the authors. To build a collection without it, name the
  other sources with `--sources`.
- **SMAP and MSL, what is in it.** Time and channel names are anonymised and
  every telemetry value is scaled to between -1 and 1 by the publisher. Many
  channels are states that take a few values only: a piece with fewer than
  ten different values is left out (165 of 444), and so is one channel that
  repeats another (P-14 is P-10). The anomaly labels are not read; the
  labelled anomalies are in the data.
- **Building Data Genome 2, licence.** The Zenodo record of release v1.0
  states CC BY 4.0 and the licence file inside that archive is MIT. In
  October 2023 the licence file of the GitHub repository was replaced by
  CC BY-SA 4.0 (share-alike). A licence that was given is not taken back for
  the copy it was given with, so the v1.0 archive from Zenodo is what is
  used (checksum as Zenodo states it), and not the current repository, the
  Kaggle competition files or the copy in `lotsa_data`.
- **Building Data Genome 2, what is read.** The publisher's cleaned meter
  files (implausible readings are empty) and, of the weather, air
  temperature, dew point and wind speed; the other weather columns are
  mostly empty. The weather of a site is a covariate in the tables of
  several of its buildings, which is the one place where a value is in more
  than one table. Two pieces of about 81 days per building.

- **ESA Anomaly Dataset.** CC BY 3.0 IGO is an attribution licence for
  intergovernmental organisations: any use, commercial or not, with credit;
  it does not let ESA's name suggest endorsement. The readings of a channel
  do not come evenly (a satellite sends its channels in packets at changing
  rates), so the channels of a mission are put on even grids of half a
  minute, ten minutes and three hours: the mean of the readings in a step,
  and for a state its last reading. This is the one source whose rows are
  computed from the recording and not the recording itself. Twelve pieces
  per grid and mission. Channels of words are not read; channels with fewer
  than ten different values are covariates only. The values are scaled and
  the dates shifted by the publisher, and the channel names are numbers.
  The files are pickles of pandas tables and are read with the loader that
  lets through only the names a table is built from. One small file of each
  archive (`channels.csv`, the description of the channels) is packed in a
  way Python cannot unpack and was not read.
- **OPSSAT-AD.** Small: 109,000 rows in passes of minutes to hours. The
  publisher's file has a row per reading; readings of the same moment are
  put side by side and a stretch ends where the satellite's pass ends.
- **Mars Express power, added later on 2026-12-07.** Figshare
  [14350445](https://doi.org/10.6084/m9.figshare.14350445.v1) (one file,
  3.8 GB), licence **CC0**. Telemetry of ESA's Mars Express spacecraft from
  August 2008 to March 2016, a row every five minutes: the electrical current
  of 33 power lines of the heaters and coolers that keep the spacecraft at
  temperature. These are the measurements. Read with them, and only used to
  describe: the sunlight on the solar panels and on the six sides (computed
  by the publisher from the spacecraft's position and attitude) and 23 flags
  of where the spacecraft points. Not read: about 560 columns the publisher
  derived for its own models (running sums of the sunlight, minutes since
  each command, distances of the orbit). It is a recording of a machine, not
  of the planet. The publisher offers the same data at other resolutions;
  only this one was taken, so no stretch of time is in the collection twice.
- **Milling robot vibration, added later on 2026-12-07.** Mendeley Data
  [n7yrzhctrt, version 2](https://doi.org/10.17632/n7yrzhctrt.2) (15 small
  files, 2 MB), licence **CC0 1.0**. Vibration of the tool tip of an
  industrial robot that mills, a thousand values a second, with and without
  a controller that damps it. Small: 62 tables. Read are the nine files that
  are recordings over time (figures 7, 9 and 11 of the paper). The files of
  figure 9 give the place along the tool path instead of the time; their
  rows are taken as readings in the order they were recorded. Not read,
  because they are not recordings over time: the surface profile of the
  milled part (figure 13), stiffness per robot position (figure 4) and the
  controller gains (figure 8). The columns of a file are separate runs and
  are not put side by side, except X and Z of the same run. This is not the
  NASA milling data of the benchmark.
- **Not taken: acoustic emission of composite panels** (Mendeley Data
  ys8r8m7bx2, TU Delft). The record states CC BY 4.0, but names as its
  source a dataset on DataverseNL (doi:10.34894/QNURER) that is under
  CC BY-SA 4.0 and has more authors than the Mendeley record. What is made
  from share-alike data must stay share-alike unless all rights holders
  agree, so the CC BY statement cannot be relied on without asking them.
  It is also a weak fit: the files hold statistics of acoustic emission
  events per window of load cycles (201 computed features), not sensor
  readings.
- **Not taken: battery formation and ageing data of the Toyota Research
  Institute** (data.matr.io/8, Cui et al., Joule 2024). The page states
  CC BY-NC 4.0. Non-commercial data is not taken.
- **Not taken: NASA's flight recorder data** ("Sample Flight Data" on
  DASHlink, 186 parameters of regional jets in service; real measurements
  and not part of the benchmark). It has no licence: the resource pages
  state "License: N/A" and the data.gov entries only "accessLevel: public".
  The description says the "appropriate parties" allowed NASA to offer it
  to the public for evaluating data mining for aviation safety, so the
  rights are an airline's and not the US government's, and public-domain
  status cannot be assumed. NASA's server did not answer on 2026-12-07, so
  the project page itself was not read. To use it, ask the contact on the
  data.gov entry for written permission.

### Wear and run-to-failure data, checked on 2026-12-09

Twenty-two datasets from a list of candidates were checked on their landing
pages and through the repositories' own interfaces (Zenodo, Mendeley Data,
Dataverse, DataCite, RWTH's record service). All state CC BY 4.0. None is
NASA data or made from it. The rule for the benchmark's domains (decided
2026-12-09): independent data of the same kind as a NASA dataset may be
trained on; NASA's own data, copies of it and data made from it may not.

Read by `real_data_tables.py` since that day:

| Dataset | Where from | Licence | What it is | Source name |
|---|---|---|---|---|
| Si IGBT under power cycling | CORA Dataverse, doi:10.34810/DATA3204 (0.3 GB) | CC BY 4.0 (record and Readme) | three power transistors switched on and off until failure: temperatures twice a second, voltage and current 50 times a second | `igbt_power_cycling` |
| Five-axis CNC milling with changeovers | Zenodo 15735480, version 1.0.1 (79 MB) | CC BY 4.0 | a milling machine's drive readings once a second on three days | `cnc_changeovers` |
| Ball bearings run to failure | Zenodo 10868257 (152 GB; a few MB read) | CC BY 4.0 | 17 bearings: temperatures, load and speed at each vibration snapshot | `paderborn_bearing` |
| Milling with varying tool wear | Mendeley Data zpxs87bjt8, version 3 (10.6 GB, 6,418 files) | CC BY 4.0 | nine end mills worn to the end of their life on three milling centres: drive signals 500 times a second, cutting forces 25,000 times a second, flank wear per run | `hannover_milling` |

- **The IGBT set is not NASA's.** The benchmark's `igbt_aging` is NASA's
  thermal overstress of other devices; this is a rig of the Universitat
  Politècnica de Catalunya, and its Readme states that the data were not
  derived from another source. The Readme cites itself as data3206, which is
  another dataset; the record is DATA3204.
- **Of the bearings only the small files were fetched:** two CSV files per
  bearing, read out of the zip archives by range requests. The vibration
  snapshots (1.4 to 3.6 MB each, 95,660 of them) were left where they are.
  Zenodo record 10805043 is an earlier, partial upload of the same set.

- **The Hannover milling set is not NASA's.** The benchmark's `milling` is
  the NASA and UC Berkeley experiment on a Matsuura machine; this is an
  experiment of Leibniz University Hannover of 2023 on other machines,
  tools and material. Every file was checked against the size and SHA-256
  the repository states.

Checked and still to fetch (all CC BY 4.0, all new to the collection):

| Dataset | Where | Size | Note |
|---|---|---|---|
| Cyclic ageing of 48 NMC cells, RWTH Aachen | doi:10.18154/RWTH-2021-04545 | 5.4 GB | the publisher's pages refuse scripted downloads |
| Drive-cycle ageing of 28 NCA cells, RWTH Aachen | doi:10.18154/RWTH-2021-02814 | 8.8 GB | as above |
| Battery ageing of 228 cells, KIT | doi:10.35097/kww7jv8ajuvchcah | 81.9 GB in one archive | the compact logs (about 5 GB) would be enough; download asks for a browser |
| Needle bearings, DLR | Zenodo 20742913 | 36.7 GB | sampling rates are not documented; open one test first |
| Flexible supercapacitors over 10,000 cycles, Tampere | Zenodo 22106814 | 13 MB | downloaded, not yet read |

Checked and not taken:

- **Already in the collection:** the XJTU battery set (Zenodo 10963339, the
  raw original of `battery_xjtu`) and the KAIST bearing set (Mendeley Data
  5hcdd3tdvb, `kaist_bearing`).
- **Turbofan sensor fault benchmark of the DLR** (Zenodo 20053482). Not made
  with NASA's C-MAPSS but with the DLR's own engine model; its degradation
  curves, however, were read off NASA reports and its sensor noise comes
  from a NASA study, every engine is 200 rows long, and it is the nearest
  look-alike of the benchmark's turbofan tables. Left out.
- **No series to forecast:** the UNSW bearing tests (about 80 snapshots a
  test), cylindrical roller bearings with milled damage (Zenodo 11108503, no
  wear over time), the DGEN 380 turbofan test bench (Zenodo 23578363, one
  second of sound at idle), a phase-field fracture simulation (Zenodo
  23532161), fatigue crack growth of metals as image fields (Mendeley Data
  dywwnjv22h) and torsional crack lengths as a PDF (Mendeley Data
  hbn8k4m6r7).
- **Small or awkward, not decided:** supercapacitor discharge curves
  (Zenodo 19221698), a second CNC set with four signals on an uneven clock
  (Zenodo 10853254), fatigue delamination of two specimens (Mendeley Data
  gj69dy4pcp), and the LCO cell with thickness readings (Zenodo 14914172,
  looked at before).

### Battery and bearing data, checked on 2026-12-11

A list of 23 candidates from the user was checked on the repositories' own
records (Zenodo, Mendeley Data, DataCite, the Dataverse of e-cienciaDatos,
UConn's Digital Commons). None is NASA data or made from it. The data are
for the development set (version 3), not for training.

Read by `real_data_tables.py` since that day (collection `real_add_v1`,
4,272 tables); the files lie in `data/00_public/<source name>`:

| Dataset | Where from | Licence | What it is | Source name |
|---|---|---|---|---|
| 280 Ah prismatic LFP cell, project TEMPEST | Zenodo 20813753 (86 MB) | CC BY 4.0 | one cell cycled 700 times: voltage, current and two surface temperatures, every second | `tempest_lfp` |
| Li plating and SEI growth | Mendeley Data m8w8sjk3vm, version 2 (1.4 GB) | CC BY 4.0 | 45 NMC coin cells charged at different rates, about 100 cycles each, every second | `li_plating` |
| SCA bearing dataset | Mendeley Data tdn96mkkpt, version 2 (0.8 GB) | CC BY 4.0 | bearings of a pulp mill: a vibration snapshot once or a few times a day for months, around a change of bearing | `sca_bearing` |
| Bearing database of the Polytechnic University of Madrid | Zenodo 3898942 (1.1 GB) | CC BY 4.0 | a roller bearing on a test bench, sound and with defects: three accelerometers | `upm_bearing` |
| Aging of Samsung INR21700-50E cells, project REBELION | e-cienciaDatos, doi:10.21950/GT4LKX (5.2 GB) | CC BY 4.0 | 160 cells aged under different charge and discharge strategies: a row every 30 seconds | `rebelion` |
| UConn-ILCC NMC/Gr battery aging | UConn Digital Commons, REIL Datasets 2 (7.8 GB) | CC BY 4.0 (LICENSE.txt of the record) | 44 Panasonic 18650 cells cycled until worn out, every second | `uconn_nmc` |

- **None of the battery sets is NASA's.** The benchmark's battery tables
  are those of NASA Ames (aging, random walk, HIRF). These four are tests
  of other laboratories on other cells; their records name the authors
  (ATTRIBUTIONS.md), among them UNED and UPV in Spain and the University
  of Connecticut with Honda Research.
- **The bearing sets are not NASA's either.** The benchmark's bearings are
  the IMS run-to-failure tests and FEMTO; these are the bearings of a pulp
  mill and a test bench of the Polytechnic University of Madrid.
- Of the SCA bearings only figures per snapshot are used (how strong and
  how peaked the vibration was, the shaft speed); the waveforms have one
  channel and would give tables without covariates.
- The UPM record is under CC BY 4.0, not CC0 as the list had it.

Checked and not taken:

- **Already in the collection:** the UCI hydraulic rig (`hydraulic`), the
  Si IGBT set of the UPC (`igbt_power_cycling`; the article in Scientific
  Data, s41597-026-09034-w, describes the same record), and Zenodo 6405084
  of Tongji University and KIT, of which `battery_cycling` reads the third
  part. Its NCA and NCM parts (580 and 737 MB) are not read; the page of
  Lemonergy holds values per cycle computed from the NCM part.
- **No series to forecast:** the LiBforSecUse release (Zenodo 6418665:
  impedance spectra and capacity check-ups, 5 MB), and Zenodo 17978940,
  which holds the PDF of an article and no data.
- **Wrong record:** Zenodo 10321771, given as a bearing set, is a 3D model.
- **Over the 10 GB limit:** the Panasonic NCR18650B ageing set (Zenodo
  7896429, 27 GB in 117 files, one per cell, so a part could be fetched),
  the UConn-ISU LFP set (16.3 GB), and the two multimodal CNC milling sets
  of KIT (doi:10.35097/hvvwn1kfwf7qt48z and doi:10.35097/vnnu3n9z7ndsnhfd,
  44.6 and 55.2 GB as one archive each, from a repository that asks for a
  browser).
- **Not reachable from here:** the MU-TCM face-milling set (doi:10.48764/3hdp-gf23,
  CC BY 4.0 by its record; the repository of Mondragon University does not
  answer from this machine) and the CMT#10-3 IGBT power cycling data (IEEE
  DataPort, doi:10.21227/zx0k-ky08, CC BY 4.0; the page asks for a login).
- **Still open:** the F-MOC fatigue data of composites (Mendeley Data
  4zm6jh8jkd, 9.2 GB, CC BY 4.0): acoustic emission, to be opened first. Read since 2026-12-13
  (collection `real_add_v2`, see the next section).

### Cyber-physical datasets, added on 2026-12-13 (collection `real_add_v2`)

The user asked for more real recordings of cyber-physical systems, closest
to the domains of the NASA benchmark first (milling, bearings, batteries,
fatigue and cracks, capacitors), then a few battery and machine sets, small
ones first ("1,000 measurements from 100 sources is worth more than 100,000
from one"). Rules: CC0 or CC BY 4.0 (no share-alike), real and continuous
recordings, at most 12 GB downloaded per dataset, nothing already in the
collections, no NASA prognostics data. Every licence below was read on the
repository's own record (Zenodo, Mendeley Data, figshare API) on
2026-12-13; all are **CC BY 4.0**. None is NASA data or made from it.

The collection holds at most five covariates per table (`--max-covariates
5`; the earlier collections allowed six). **The raw downloads were deleted
after the build**, as the user asked: to rebuild the collection, fetch the
files again (the readers' docstrings say which files) into
`data/00_public/<source name>`. Each download was checked against the
checksum its repository states (Zenodo MD5, Mendeley SHA-256, figshare MD5,
CRC of the zip member for files read out of an archive).

The collection: `data/01_real_tables/real_add_v2`, 5,995 tables, 10.6
million rows, 25 sources, 196 MB, built in 9 minutes. "Tables" below is
the number of its tables per source.

| Dataset | Where from (what was fetched) | What it is | Source name | Tables |
|---|---|---|---|---|
| Milling cutters used until they failed (Rzeszów University of Technology) | figshare 28589216; 53 of 968 cycles read out of the 25 GB zip (1.7 GB) | 14 cutters, 968 milling cycles; 8 accelerometers at 25 kHz, 12 current clamps | `rzeszow_milling` | 343 |
| Milling forces and tool wear, tools T01-T03 | Mendeley tczdvdhtvh, version 1; three force records (3.7 GB) out of a byte-split 6 GB zip | three end mills over about 1,000 cuts each, Kistler forces at 25 kHz | `milling_force_wear` | 153 |
| XJTU-SY bearings, run to failure | Zenodo 24373802 (1.1 GB) | ten bearings until failure, two accelerometers, a snapshot every minute | `xjtu_sy_bearing` | 175 |
| i-CNC milling vibration and chatter (University of Patras, CNC Solutions) | Zenodo 15308467 (3.0 GB) | two CNC machines cutting, bursts of a two-axis accelerometer at 10 kHz | `icnc_milling` | 232 |
| Trochoidal milling (UPV/EHU, Tecnológico de Monterrey) | Zenodo 23688554 (1.5 GB) | 72 tests with 8, 10 and 12 mm end mills: forces at 25 kHz, spindle power | `trochoidal_milling` | 331 |
| Wind turbine blade in a fatigue test (ETH Zurich, IMP PAN) | Zenodo 13692213; the curated strain file (0.5 GB) out of the 1.7 GB zip | 1.8 million load cycles, 17 strain gauges and a thermocouple, two crack extensions | `blade_fatigue` | 161 |
| Steel beams in fatigue, fibre-optic strain (TU Braunschweig) | Zenodo 23033202 (0.08 GB) | four beams with web cut-outs, strain read at 1,649 places every 10,000 cycles | `steel_fatigue_dfos` | 15 |
| Supercapacitor discharge curves (University of Innsbruck) | Zenodo 19221698 (0.08 GB) | 96 curves of 25 F and 50 F devices of six makers | `supercap_discharge` | 96 |
| Flexible supercapacitors over 10,000 cycles (Tampere University) | Zenodo 22106814 (13 MB, on disk since 2026-12-09) | cycler logs of six devices: long-term cycling and the tests around it | `tampere_supercapacitor` | 204 |
| Fuel cell stack, accelerated stress tests (FCLAB) | Mendeley dygg6swnpt, version 3; the three continuous logs (0.5 GB) | 22-cell stack under square-wave load for 24 to 104 hours | `fuel_cell_stack` | 278 |
| DGEN 380 turbofan on a test bench (Safran Tech) | Zenodo 13860307 (1.0 GB) | four 40 s recordings: 9 accelerometer channels, 11 microphones | `dgen_turbofan` | 283 |
| Fatigue of composite laminates (F-MOC, TU Delft) | Mendeley 4zm6jh8jkd (9.2 GB, fetched 2026-12-11) | seven laminates to failure: acoustic emission and rig signals | `fmoc_composites` | 126 |
| Lithium-ion cells under a forklift's load (Aalborg University) | Mendeley yz4pttm73n, version 2; 17 ageing logs (0.5 GB of 4.9) | three prismatic cells, a load profile from a forklift in use | `forklift_battery` | 443 |
| Zero-gap redox flow cells (KCrPDTA, 59 cells) | Zenodo 21238174; BatteryData.zip (0.7 GB of 1.5) | 50 cycles per cell: voltage, current, ambient temperature | `redox_flow` | 220 |
| Lithium-ion cell ageing, 48 cells (University of Bayreuth) | Zenodo 15755725 (0.9 GB) | short ageing tests on a Basytec tester | `bayreuth_cells` | 235 |
| LFP cells cycled to end of life, 77 cells (HUST) | Mendeley nsc7hnsg4s, version 2 (1.2 GB) | one charge protocol, different multi-stage discharges, every cycle | `hust_lfp` | 500 |
| Robot-built coin cells, AutoBASS (Helmholtz Institute Ulm) | Zenodo 7299473, version 2; the file of finished cells (1.5 GB) | 47 NMC coin cells formed and cycled up to 500 times | `autobass_coin` | 327 |
| 300 kW ORC turbogenerator (IMP PAN, Marani) | Zenodo 24497285 (4 MB) | run-ups and run-downs: shaft vibration per window, plant process data | `orc_turbogenerator` | 32 |
| Large machine tool warming up (UPV/EHU) | Zenodo 16579804 (0.06 GB) | 25 hours: drive loads and temperatures, 49 thermocouples, 14 deformation bars | `machine_tool_heating` | 40 |
| Axial ball bearings with spalls (DLR, Tekniker) | Mendeley chwhh9n3bf, version 2 (0.16 GB) | 28 recordings, six spall sizes, four loads | `dlr_axial_bearing` | 168 |
| Engine main journal bearings in a climatic chamber (NUST, Air University) | Mendeley 3fcrrdjjvk, version 5 (0.27 GB) | logs of the shaker controller: three accelerometers, demand, drive | `engine_journal_bearing` | 388 |
| Industrial screw driving (TU Dortmund) | Zenodo 23853641, version 1.2.4 (0.3 GB) | 34,000 runs in six scenarios: torque and angle | `screw_driving` | 360 |
| HUST bearings (Hanoi University of Science and Technology) | Mendeley cbv7jyx4p9, version 3 (0.7 GB) | 99 recordings, five bearing types, six faults | `hust_bearing` | 297 |
| Bearings at changing speed (University of Ottawa) | Mendeley v43hmbwxpm, version 2 (0.8 GB) | 60 recordings at 200 kHz: accelerometer and shaft encoder | `ottawa_bearing` | 240 |
| Synchronous generators with internal faults (University of São Paulo) | Zenodo 13685630, release v1.0.2 (1.2 GB) | 2 and 3 kVA machines at fixed and variable speed: voltages and currents | `synchronous_generators` | 348 |

Notes:

- **Read in part, out of large archives.** The Rzeszów milling archive is
  25 GB in one zip: 4 milling cycles per cutter (53 cycles, about 1.7 GB)
  were read out of it by range requests, with the zip's CRC check. The
  milling force data come as a 6 GB zip split into byte volumes, with code
  and model files beside them: only the force records of tools T01 to T03
  (3.7 GB) were read out of it. Of the wind turbine blade archive (1.7 GB,
  mostly 12,795 guided-wave files) only the curated strain and temperature
  file (0.5 GB) was read. Of the forklift cells, the ageing logs of six of
  about fifty rounds per cell; of the redox flow record only the battery
  data archive (not the figure files).
- **Not NASA's.** The benchmark's milling is the NASA and UC Berkeley
  experiment, its bearings are IMS and FEMTO, its batteries NASA Ames, its
  turbofan C-MAPSS and N-CMAPSS (simulated), its capacitors and IGBTs NASA
  Ames ageing tests, its composites NASA's CFRP coupons. The datasets here
  are other laboratories' tests on other machines and parts; the DGEN 380
  is a real engine on Safran's test bench.
- **XJTU-SY.** The data was released in 2018 by Xi'an Jiaotong University
  without a licence; in 2026 one of its authors (Biao Wang) uploaded two of
  the three operating conditions to Zenodo under CC BY 4.0, and that upload
  is what is used.
- **Synchronous generators.** The Zenodo record is a release of the
  publisher's GitHub repository; its LICENSE.txt is the CC BY 4.0 text.
- **HUST cells.** Python pickles of pandas tables, read with the loader
  that lets through only the names a table of numbers is built from (two
  numpy names for single numbers were added to it).
- **Views by cycle.** Where the slow change over a life matters (milling
  tools, XJTU-SY bearings, the blade, the fuel cell stack, the forklift and
  HUST cells), a view with one row per cut, minute, 1,000 load cycles or
  battery cycle is added, as for the earlier sources.
- **Engine journal bearings.** The record's larger archive (254 MB) holds
  its logs as Word and RTF reports only; the 134 CSV logs of the smaller
  archive are what is read.
- **F-MOC** (Mendeley 4zm6jh8jkd, downloaded on 2026-12-11) is in this
  collection for the first time; its raw files are kept in
  `D:\Basin\claude_scratch\public_new\fmoc_composites` because they were
  fetched for the development set.

Checked on 2026-12-13 and not taken: the medical-device battery set
(Zenodo 17390606, simulated by its own description), the aviation piston
pump data (Mendeley xw8gjjk9km, "obtained from simulated tests"), the
Oxford battery degradation sets (ODbL), the 4TU acoustic emission data of
crack growth in FM94 epoxy (4TU terms of use, not CC), Zenodo 279783p5df's
cell (a copy of a UCL file next to simulation results), the Navy pump set
of 4TU (CC0, but one 20.8 GB archive), two records that are restricted or
under embargo (Zenodo 15613954, 23320044), the Ottawa bearing set with
added noise (Zenodo 17972208), and the Battery Data Commons, batteryarchive
and IEEE DataPort leads (no licence found, or a login asked). Shortlisted
and checked but not fetched this time (all CC BY 4.0): Fraunhofer LBF wind
turbine (Zenodo 11820598), KAIST bearings at varying speed (Mendeley
j8d8pfkvj2), spur gearbox of Jinan (Mendeley gwdwjyyk39), AURSAD (Zenodo
4559556), Hill of Towie (Zenodo
14870023), ISU-ILCC (figshare 22582234), second-life batteries (Zenodo
14859405), Offenburg LFP (Zenodo 22939281), 40/280 Ah cells (Zenodo
14576042), Birmingham LFP (Zenodo 22286450), Panasonic NCR18650B (Zenodo
7896429), Empa Aurora coin cells (Zenodo 15481956).

### Second batch, added on 2026-12-13 (collection `real_add_v3`)

After a last search the user asked for the eight sets nearest to NASA's
domains that were not yet used, and for three or four more battery sets,
on the condition that batteries must not come to dominate the real data:
there are many more battery sets to be found than other cyber-physical
ones. The battery sources here give about 150 tables each or fewer. Same
rules and checks as the first batch above; the raw downloads were deleted
after the build, and each download was checked against the repository's
checksum (or the zip's CRC where only part of an archive was read). Every
readme that came with the data was searched for licence text as well.

The collection: `data/01_real_tables/real_add_v3`, 1,443 tables,
2.8 million rows, 12 sources, at most five covariates per table.

| Dataset | Where from (what was fetched) | What it is | Source name | Tables |
|---|---|---|---|---|
| Guided waves through a wind turbine blade in fatigue (ETH Zurich) | Zenodo 13692213; the whole 1.7 GB archive, of which the averaged waves at 60 and 100 kHz are read | a 5-cycle burst every 1,000 load cycles over 1.8 million cycles, four sensors at 5 MHz | `blade_guided_waves` | 91 |
| 3D-printed robotic grippers run to failure (University of Porto) | Zenodo 23900128, version 1.0; arms 1 and 2 (1.9 GB of 3.8) | 22 one-hour sessions until failure, an accelerometer and a piezoelectric sensor | `gripper_wear` | 131 |
| Electromechanical cylinder on the ZeMA test bed (ZeMA, PTB) | Zenodo 5185953 (2.7 GB) | 4,766 working cycles over 17 days: motor currents, force, pressure, velocity, vibration, sound | `zema_cylinder` | 110 |
| 3.3 kV SiC MOSFET traction converter test rig (Mitsubishi modules) | Zenodo 20395811; the two RAW archives (0.22 GB) | a 1 MW converter in a mission profile: electrical log, 31 chip and coolant temperatures, a 20 kHz log | `sic_traction_converter` | 32 |
| CFRP tubes in multiaxial fatigue | Zenodo 17963959 (0.5 GB), **CC0** | peak and valley of every load cycle, axial and torsional, and snapshots of the cycles | `cfrp_tube_fatigue` | 155 |
| Lamb waves in a CFRP plate from -50 to 50 °C (IMP PAN) | Zenodo 7018859 (0.54 GB) | bursts of 20 to 250 kHz, seven sensors at 10 MHz; the climate chamber log | `cfrp_lamb_waves` | 162 |
| Guided waves through a water tank, 2012-2020 | Zenodo 18879904 (1.4 GB) | 120 measurements over eight years, 72 transducer pairs at 5 MHz | `water_tank_waves` | 190 |
| KAIST bearings at varying speed | Mendeley j8d8pfkvj2, version 7; run 5 of four bearing states (2.8 GB) out of the 5.5 GB archive | two housings' vibration at 25.6 kHz, motor currents at 100 kHz, speed | `kaist_varying_speed` | 119 |
| ISU-ILCC battery ageing (Iowa State University) | figshare 22582234, version 2; reference tests of 40 of the 238 cells (0.16 GB of the 0.9 GB archive) | slow discharges at the first, a middle and the last reference test | `isu_ilcc_cells` | 125 |
| Retired cells in a second life (Shandong University) | Zenodo 14859405; the second-life phase (1.8 GB of 4.5) | 86 NMC cells cycled again after their first life, every 10 s | `second_life_cells` | 159 |
| Large-format LFP storage cells (Offenburg University of Applied Sciences) | Zenodo 22939281, version 1.1 (2.5 GB); the check-ups are read | capacity and resistance tests every few hundred cycles | `offenburg_lfp` | 59 |
| Panasonic NCR18650B cells under car load profiles (VIRTUAL VEHICLE) | Zenodo 7896429; six of 116 cell files (1.2 GB of 27) | 37 ageing profiles to end of life, reference tests between blocks | `panasonic_ev_cells` | 110 |

Notes:

- **Licences.** All CC BY 4.0 except the CFRP tubes (CC0). The readmes of
  the Offenburg, gripper and Lamb wave sets state CC BY 4.0 themselves.
- **Not NASA's.** NASA's lap-joint set (Lamb waves through a growing crack
  in aluminium) is the nearest kind to the guided-wave sets here; these are
  other laboratories' tests on a wind turbine blade, a composite plate and
  a steel tank. The SiC converter is not NASA's MOSFET or IGBT ageing.
- **Partial reads.** KAIST: run 5 of each bearing state was read out of the
  5.5 GB archive by range requests and kept as parquet files. ISU-ILCC:
  the reference-test files of every sixth cell, out of the archive by range
  requests; the 10 GB of cycling files were not fetched. Offenburg: the
  complete cycling files are 2.4 GB per cell unpacked and were not read.
- **Blade.** The same record as `blade_fatigue` (strains); here its
  guided waves. The record's 50 kHz files hold raw waveforms only, so the
  averaged ones at 60 and 100 kHz are read.
- **Grippers.** The piezoelectric sensor of arm 2 was replaced after
  session 14; its values are multiplied by the publisher's calibration
  factor (metadata of the record), so that all sessions share one scale.
- **Rejected on licence: the IMDEA current-ripple battery set** (Zenodo
  18019320). The record states CC BY 4.0, but the readme inside the data
  states "Creative Commons Attribution-NonCommercial-NoDerivatives". With
  the two in conflict the set is not used. It was replaced by the Panasonic
  NCR18650B cells.
- **Rejected in the last search:** a power-converter fault set (Zenodo
  20484338, simulated on a hardware-in-the-loop rig), the Granada guided-
  wave fatigue set (CC BY-NC-ND), the Aalborg power-cycling set on IEEE
  DataPort (login, no licence shown). Nothing openly licensed was found
  for electrolytic capacitor or transistor ageing outside NASA's own data.

### Battery datasets, added on 2026-12-20 (collection `real_add_v4_batteries`)

Basin-Tiny trailed Timestral-28M on batteries, both on NASA and on the
operational sensor benchmark, so the user asked for more battery
recordings for the training data of the coming larger models. A search of
2026-12-20 (record metadata only) found about 60 openly licensed battery
records that are not yet used. The user's rules for this batch: take every
record under 10 GB whole and a spread-out part of larger ones; at most
1,000 tables per source (new build option `--max-tables-per-source`);
randomised-current tests of other laboratories are allowed (only NASA's
own data and copies of it are excluded); delete the raw downloads after
the build. 62 records were built into 62 sources; the batteries now far
outnumber the other kinds of real data, which the user accepted.

The collection: `data/01_real_tables/real_add_v4_batteries`, 36,212
tables, 64.5 million rows, at most five covariates per table, built
2026-12-20 in 28 minutes. No source reached the 1,000-table limit; 17
identical tables were left out. The readers are in
`src/01_data_generation/real_battery_a.py` to `real_battery_f.py`, merged
in `real_battery_sources.py`; each reader's docstring says what was read
and how the pieces were spread over cells, conditions and life.

Licences were read from each record's own metadata (Zenodo API, DataCite
`rightsList`, the Mendeley public API, the Dataverse and figshare APIs,
the DepositOnce page) on 2026-12-20, and every readme, licence or text file
that came with a download was searched for licence text and for "NASA".
All 62 records are CC BY 4.0; none of the files contradicts its record.
Downloads were checked against the repository's checksums where it gives
them. No code that came with a download was run, and no pickle was read.

| Dataset | Where from (what was fetched) | Source name | Tables |
|---|---|---|---:|
| 100 Ah LFP prismatic cells in development, 110 cells (Morrow) | Zenodo 24261116 | `morrow_lfp_prismatic` | 687 |
| CALB 58 Ah NMC prismatic cells, ageing and characterisation (NEXTBMS) | Zenodo 25019208; ageing and characterisation archives | `calb_nmc_prismatic` | 798 |
| 40 Ah Lishen and 280 Ah CATL/EVE LFP cells at several depths of discharge | Zenodo 14576042; one cell of 8 of the 15 conditions | `lfp_dod_cycling` | 686 |
| LG M50T 21700 cells, drive-cycle ageing (Imperial College) | Zenodo 10637534; 15 raw files of experiment 4 | `lg_m50t_drive_cycles` | 658 |
| LG M50T 21700 cells, reference tests over ageing (Imperial College) | Zenodo 7235858 | `lg_m50t_rpt` | 690 |
| Parallel-connected packs under thermal gradients (Imperial College) | Zenodo 10207731; 48 of the pack cycling logs | `parallel_packs_thermal` | 708 |
| LG M50 cells stored under 39 conditions, reference tests (WMG) | Zenodo 14577286; 277 reference-test files | `wmg_calendar_lgm50` | 888 |
| Retired LFP cells, pulse tests | Zenodo 25284388; part of the pulse workbooks | `retired_lfp_pulses` | 558 |
| LMO and NMC cells, pulse tests (TBSI-Lijing) | Zenodo 13360631; 9 cells of each of 4 types | `lijing_pulses` | 734 |
| Nine NMC cylindrical cells of different designs, cycling | Zenodo 16538328; measured data only | `nmc_cylindrical_9` | 649 |
| Sunwoda cells, cycling (TBSI) | Zenodo 10715209; raw data | `sunwoda_cells` | 765 |
| LFP 18650 cells aged at different C-rates (Birmingham) | Zenodo 22286450 | `birmingham_lfp_crate` | 724 |
| 199 NMC and LFP coin cells built by a robot (Empa) | Zenodo 15481956 | `empa_aurora_coin` | 793 |
| 88 coin cells under uneven, randomised usage (Cambridge) | Zenodo 6645536 | `cambridge_uneven_coin` | 526 |
| Second-life cells under random discharge | Zenodo 14622369; cycling archives, not the SEM images | `che_random_discharge` | 387 |
| Lithium-ion cells cycled with impedance check-ups (Cambridge) | Zenodo 3633835; cycling logs, not the impedance spectra | `cambridge_capacity_cells` | 392 |
| Duracell AAA alkaline cells discharged | Zenodo 20802274 | `duracell_alkaline` | 163 |
| Melasta LCO pouch cells, power availability tests | Zenodo 17334615 | `melasta_lco_pouch` | 347 |
| Sodium-ion coin cells, formation and cycling | Zenodo 7981011 | `naion_formation_coin` | 462 |
| Sodium-ion cells, drive-cycle and pulse tests (HiNa, Transimage) | Zenodo 13836819 | `sodium_ion_dynamic` | 536 |
| Sodium-ion and lithium-ion 18650 cells discharged in the cold | Zenodo 17349276 | `naion_cold_18650` | 862 |
| Sodium-ion 12 V starter pack, cold-start pulses | Zenodo 17459188; sodium-ion pack only | `naion_starter_pack` | 198 |
| Sodium-metal chloride (ZEBRA) cells | Zenodo 18258593; cycling data, not the CT scans | `zebra_cells` | 327 |
| Sodium-metal chloride (ZEBRA) modules | Zenodo 18258593, Zenodo 18743065; cycling data of both records | `zebra_modules` | 813 |
| 1200 Ah OPzS lead-acid battery bank | Zenodo 17252822 | `opzs_lead_acid` | 526 |
| Zinc-iodine hybrid flow battery cells | Zenodo 18961879; cycling logs | `zinc_iodine_flow` | 231 |
| Pouch cells with fibre Bragg grating sensors, WLTP and thermal abuse | Zenodo 15388590 | `fbg_pouch_cells` | 635 |
| Cells tested with active cooling, eight thermocouples | Zenodo 13808866 | `active_cooling_cells` | 527 |
| Tesla Model 3 2170 cells, drive cycles at six temperatures (McMaster) | Borealis ZVTR4B; open data, not the tools | `mcmaster_tesla_2170` | 731 |
| Porsche Taycan LG E66 cell and 12-cell module (McMaster) | Borealis 7JP3NM | `mcmaster_taycan_e66` | 639 |
| 72-cell PHEV pack with thermal faults made on purpose (McMaster) | Borealis THZTJC; drive-cycle data | `mcmaster_phev_pack_faults` | 356 |
| Turnigy Graphene 5 Ah LiPo cells, drive cycles (McMaster) | Mendeley 4fx8cjprxm | `kollmeyer_turnigy_graphene` | 586 |
| Samsung 30T 21700 cells, drive cycles (McMaster) | Mendeley 9xyvy2njj3 | `kollmeyer_samsung_30t` | 387 |
| Six second-life EV packs in grid frequency regulation (Dalhousie) | Mendeley sbh8pnpnmn | `second_life_ev_packs_fr` | 861 |
| CALB 58 Ah prismatic cells, characterisation and drive cycles | Mendeley ycx459r5c3; processed data | `calb_l148n58a_drive_cycles` | 783 |
| A123 LFP cylindrical cell, OCV and dynamic tests | Mendeley p8kf893yv3 | `a123_lfp_dynamic` | 615 |
| LiFeYPO4 cells aged by constant current and WLTC | Mendeley 47v5zdg4tw; measured data | `lifeypo4_wltc_ageing` | 668 |
| NMC and LFP cells under DST, FUDS, UDDS and US06 cycles | Mendeley rnvb47fp4t | `dst_fuds_drive_cycles` | 75 |
| LFP, NCA and NMC 18650 cells, drive cycles and pulses (Malaya) | Mendeley 29kw38kzwj | `malaya_18650_cells` | 651 |
| Cells aged under different cooling methods | Mendeley p98wcs3g4b | `cooling_ageing_cells` | 580 |
| Molicel P45B 1s4p module with coolant and 22 temperatures | Zenodo 18405243 | `molicel_p45b_module` | 129 |
| 18S 280 Ah LFP storage pack, CCCV and drive cycle | Zenodo 20816912 | `lfp_storage_pack_18s` | 170 |
| 78 modules of three parallel cells at different states of health | Mendeley ssrgfmb8vw | `parallel_module_soh` | 454 |
| Parallel-connected cells, full factorial design of experiments | Mendeley zh58byr53c; processed data | `stanford_parallel_modules` | 713 |
| LG MJ1 cells aged under two-stage fast charging | Mendeley 75dyz5mt6d; ageing records, not the SEM images | `mj1_two_stage_fast_charge` | 536 |
| LFP two-cell series pack, pulse trains at five temperatures | Zenodo 23372521; data, not the code | `lfp_series_pack_pulses` | 710 |
| 60 Samsung 30Q cells aged to the knee point | Mendeley zn82y35zr8 | `samsung_30q_knee` | 787 |
| 12 Samsung 20R cells under four fast-charging protocols | Mendeley y328pbyvy4 | `samsung_20r_fast_charge` | 657 |
| 228 Ah LFP mining cells, early calendar ageing | Mendeley dhr726bk6z; version 2 and the seventh cell | `mining_lfp_calendar` | 543 |
| Six commercial sodium-ion cells down to -42 °C (RWTH) | Mendeley shn72p2y8t | `sodium_ion_low_temp` | 626 |
| Grid battery storage container, nine racks at cell level | Zenodo 20094787; two of eight months | `grid_bess_racks` | 842 |
| eVTOL battery cells under flight mission profiles (Carnegie Mellon) | KiltHub 14226830 | `evtol_cells` | 661 |
| Energy storage power station, cells in operation | Zenodo 18471156 | `storage_station_cells` | 731 |
| PV-battery systems at two sites in Myanmar, 5 min | Zenodo 24679133 | `myanmar_pv_bess` | 376 |
| PV and battery microgrid in Shenzhen (OpenCEM) | Zenodo 21436223; records, not the sky images | `opencem_microgrid` | 424 |
| 100 home batteries, NextGen trial in the ACT | Zenodo 14885589 | `nextgen_home_batteries` | 699 |
| 50 Ah LFP prismatic cells ageing (SIT) | figshare (SIT) 32101523; 6 of the 22 cells | `sit_lfp_prismatic` | 569 |
| 36-cell pack, CC-CV and WLTP, BMS over CAN | CORA data2395 | `upc_pack_wltp` | 831 |
| LG M50LT cells, 12 drive cycles at 5 temperatures (TU Berlin) | DepositOnce depositonce-21133 | `tub_drive_cycles` | 693 |
| LG M50LT cells with an internal thermocouple (TU Berlin) | DepositOnce depositonce-25110 | `tub_internal_temperature` | 519 |
| NMC, NCA and LFP cells under randomised current (Turku) | Fairdata b07462e8; the raw data archive | `fairdata_random_current` | 808 |
| 15 LFP 18650 cells, design of experiments on ageing (TU Berlin) | DepositOnce depositonce-24800 | `tub_lfp_doe` | 532 |

Notes:

- **Not NASA's.** None of these records is NASA data or made from it. The
  randomised-current tests (`cambridge_uneven_coin`,
  `che_random_discharge`, `fairdata_random_current`) are other
  laboratories' tests of a similar design to NASA's randomised battery
  usage set; the user decided that a similar design is no reason to leave
  them out. The search rejected five records that are copies of NASA's
  battery data or built on it: Zenodo 15277374 and 23180066, Mendeley
  7ctkcfnsdw, 7dkmgbspfg and sxtrrxkbmm.
- **Not test data.** The battery datasets of the operational sensor
  benchmark (e-bike pack, RISE second-life storage, RWTH home storage) are
  not part of this collection, nor any other part of their records.
- **Fairdata.** The randomised-current set needs a browser session to
  download; the user downloaded its raw data archive by hand. The record's
  documentation could not be downloaded.
- **Conversions.** Formats the project cannot read directly were
  converted once into parquet before reading, with packages run outside
  the project environment: Excel workbooks (openpyxl, calamine), 7z
  archives (py7zr), MATLAB table objects (mat-io), BioLogic `.mpr` files
  (galvani) and MDF `.mf4` files (asammdf). The build itself needs none of
  them; to rebuild a source, the raw data must be downloaded and converted
  again as its reader's docstring says.
- **Left out:**
  - the EV fleet of 515 vehicles (Zenodo 10656500): its files are pickled
    PyTorch tensors, which cannot be read without running code;
  - the M50 internal-temperature ageing set (Mendeley bf6fksxpp2): 28 GB
    of MATLAB table objects, one of them 22.5 GB, that cannot be read
    within the memory limit;
  - sodium-ion cycling curves (Mendeley 4mztcdc4gt): capacity curves, not
    time series.
- **Licence not confirmed, not used:** Michigan Deep Blue, TUM mediaTUM and
  RWTH records without a licence in their metadata, and IEEE DataPort
  records (a login is needed).
- The raw downloads (about 75 GB in `D:\Basin\claude_scratch\battery_raw`)
  were deleted after the build.

### Cyber-physical datasets, added on 2026-12-21 (collection `real_add_v5_cps`)

After the batteries, the user asked for more real recordings of the other
kinds of data in Basin's two benchmarks: capacitors and power electronics,
engines, composite-material fatigue, machining, and bearings and gears. A
search of 2026-12-20 (record metadata only) found about 90 candidates. The
user's rule for this batch: take only the substantial, high-quality datasets
that resemble the benchmark data (NASA and the operational sensor benchmark),
even if that means five or six per kind, so as not to dilute the training data
with weak recordings. 29 were chosen and downloaded; each was then inspected,
and 6 were dropped (below). The 23 kept give 24 sources (the MetSuperCap
records are split in two). The other rules are those of the battery batch:
records under 10 GB whole, a spread-out part of larger ones, at most 1,000
tables per source, raw downloads deleted after the build.

The collection: `data/01_real_tables/real_add_v5_cps`, 11,652 tables, 21.3
million rows, at most five covariates per table, built 2026-12-21 from 24
sources. The readers are in `src/01_data_generation/real_cps_a.py` to
`real_cps_e.py`, merged in `real_cps_sources.py`; each reader's docstring says
what was read and how the pieces were spread over units, conditions and life.
Where the data has bursts (vibration snapshots, guided waves, acoustic
emission), the readers follow the NASA benchmark's conversion: a few bursts
kept whole, plus a trend view over the whole life with one row per burst.
`QUALITY.md` in the collection folder ranks the sources.

Licences were read from each record's own metadata (Zenodo API, DataCite
`rightsList`, the Mendeley public API, the Dataverse and figshare APIs) on
2026-12-20 and 2026-12-21, and every readme, licence or text file that came
with a download was searched for licence text and for "NASA". 21 sources are
CC BY 4.0 and 3 sources (4 records) are CC0 1.0; none of the files contradicts
its record (two dropped datasets did, see below). No code that came with a
download was run, and no pickle was read.

| Kind | Dataset | Where from (what was fetched) | Source name | Licence | Tables |
|---|---|---|---|---|---:|
| capacitors | Supercapacitors aged at 65 °C, check-ups up to 43,000 cycles (MetSuperCap, INRIM) | Zenodo community MetSuperCap; 52 records, without impedance spectra | `metsupercap_ageing` | CC BY 4.0 | 366 |
| capacitors | Supercapacitors and modules from -40 to +70 °C, 1,000 h float ageing (MetSuperCap) | Zenodo community MetSuperCap; 40 records, without impedance spectra and training logs | `metsupercap_temperature` | CC BY 4.0 | 330 |
| capacitors | 8 hybrid supercapacitors aged to 70 % under fast-charging strategies | figshare 29153561 | `hybrid_supercap_fastcharge` | CC BY 4.0 | 506 |
| power electronics | 60 kVA grid converter, line-to-line and three-phase faults, 10 kHz | Zenodo 24424837 | `converter_faults_60kva` | CC BY 4.0 | 557 |
| engines | Ship main engine and two generators, three months at 1 s (ARC Gloria) | Zenodo 18330661 | `arc_gloria_ship` | CC BY 4.0 | 617 |
| engines | Airline turbofan take-off snapshots over 4-5 years (MAGNE) | Zenodo 25364071; observations only | `magne_egt_margin` | CC BY 4.0 | 110 |
| engines | Spark-ignition engine sensors at 2 kHz with exhaust-gas analyser | Zenodo 25134796; data files, not the loaders | `si_engine_emissions` | CC BY 4.0 | 544 |
| engines | Diesel-CNG dual-fuel engine: cylinder pressure, knock, injection per crank degree | Mendeley 2yvx7f9yfm; TDMS files and two workbooks | `dual_fuel_engine` | CC BY 4.0 | 448 |
| engines | Five tractors, about 1,245 h of field work, CAN bus at 5 Hz | Zenodo 14619787; whole-year CSVs, not the pickled files | `tractor_mission_profiles` | CC BY 4.0 | 722 |
| composites | Composite fan-blade panel to failure: guided waves, 16 FBG strains, machine log (MORPHO) | Zenodo 14627730; actuator 1 of the guided waves | `morpho_fan_blade_panel` | CC BY 4.0 | 478 |
| composites | Bonded composite joints with a growing disbond, FBG strain over ~1M cycles (TU Braunschweig) | Zenodo 16794593, Zenodo 16780390, Zenodo 16793215; FBG and test-rig data of three records, not the images | `bondline_cls_fbg` | CC BY 4.0 | 396 |
| composites | 149 carbon-fibre tubes under multiaxial fatigue (TH Köln) | Mendeley jpk2t755vg | `cfrp_tube_multiaxial_thk` | CC BY 4.0 | 626 |
| composites | 13 carbon-epoxy coupons, 4 lay-ups, fatigued to failure (TU Delft) | 4TU 2b9a6683; machine logs of 13 coupons, by range reads | `coupon_fatigue_energy` | CC0 1.0 | 175 |
| composites | 21 glass-fibre cross-ply specimens fatigued to fracture (TU Delft) | 4TU 8b067ae3; the raw fatigue logs | `eglass_crossply_fatigue` | CC0 1.0 | 268 |
| machining | 25 end mills from new to worn: vibration, forces, spindle current (MSTW) | figshare 31801795; 150 of 848 recordings, by range reads | `mstw_endmill` | CC BY 4.0 | 864 |
| machining | 7 drills run to breakage in Inconel 718: spindle and feed currents | DIPC Dataverse TTACDO | `inconel_drilling` | CC BY 4.0 | 831 |
| machining | Thin-wall Ti6Al4V end milling: 6-axis forces, accelerations, laser distance | Zenodo 24503092; preprocessed sensor data | `ti_thin_wall_milling` | CC BY 4.0 | 703 |
| machining | Turning with chatter: boring-bar and tool-post accelerations, microphone at 160 kHz | Mendeley hvm4wh3jzx; the raw time series | `chatter_turning` | CC BY 4.0 | 802 |
| bearings | 45 rolling bearings run to failure: vibration, AE, temperature, torque (CEITEC) | EOSC CZ m1qyd-htm14; 4 tests whole, AE logs and 8 records of the others | `ceitec_bearing` | CC BY 4.0 | 788 |
| bearings | Two bearings run to failure at 250 rpm and variable ~50 rpm (UiA) | DataverseNO BG1QNG, DataverseNO NZJOIS; Test 1 whole, every third file of Test 3 | `uia_bearing` | CC0 1.0 | 387 |
| gears | Spur gear wear run to failure, two accelerometers (UNSW) | Mendeley p2yryg9k6z | `unsw_gear_wear` | CC BY 4.0 | 240 |
| bearings | Three self-aligning ball bearings run to failure, 5-min snapshots (Ferrara) | Mendeley zz8hpyx939; Part 2 of two | `ferrara_bearing` | CC BY 4.0 | 193 |
| gears | Three-stage planetary gearbox run to sun-gear failure over 1,006 h (Ferrara) | Mendeley 3n94byb6fk, Mendeley w76ff4r2jh, Mendeley 4kbmt4ht46; every fourth hour, by range reads | `ferrara_planetary_gearbox` | CC BY 4.0 | 225 |
| bearings | Vertical motor-pump with journal-bearing clearance faults, 16 channels | Mendeley x2hrn4vfrt | `journal_bearing_pump` | CC BY 4.0 | 476 |

Notes:

- **Not NASA's, not test data.** None of these records is NASA data or made
  from it, and none is a record of the operational sensor benchmark or a
  validation source. The benchmark's planetary gearbox (Zenodo 24981437)
  and titanium milling (figshare 27323346) are other records than
  `ferrara_planetary_gearbox` and `ti_thin_wall_milling`.
- **MetSuperCap records.** The two MetSuperCap sources read records of the
  Zenodo community "Metrology for static and dynamic characterization of
  supercapacitors" (EURAMET 23IND04), each CC BY 4.0 with its own DOI
  10.5281/zenodo.<record>.
  `metsupercap_ageing`: 24555942, 24556150, 24537215, 24556268, 22900242,
  24556458, 23364244, 24561767, 24564758, 24565089, 24565441, 24566804,
  24558916, 24566660, 23207395, 23207599, 23235839, 23235952, 23236137,
  23389545, 23236242, 23389659, 23366714, 23389772, 23366892, 23366811,
  23389981, 23367016, 23391623, 23397034, 23397196, 23397410, 24556696,
  23397865, 23391758, 23391908, 23396742, 24557517, 23471251, 23474215,
  23474674, 24557756, 19256329, 23529360, 23530043, 23534292, 23531098,
  23534401, 23557953, 23558657, 23559262, 23563339, 23559860.
  `metsupercap_temperature`: 24972828, 24972766, 24972671, 24972354, 24972135,
  24589162, 24588815, 24587939, 19221571, 18377384, 18376328, 24062074,
  24062003, 24061881, 24061793, 24061702, 24061593, 23982155, 23982095,
  23982035, 23981986, 23981935, 23947679, 20273782, 20273477, 20272752,
  20272380, 20271835, 20271573, 20209142, 20208983, 20208908, 20208833,
  20208751, 20208473, 20206940, 20067760, 20055475, 20055208, 19259145.
- **Ferrara bearings.** The readme of Mendeley zz8hpyx939 names CC BY-NC-ND
  4.0, but only for the journal article it refers to; the dataset record
  is CC BY 4.0.
- **Dropped after inspection:**
  - industrial punching (Zenodo 14782453): the record says CC BY 4.0, but
    its datasheet says CC BY-NC-SA 4.0;
  - tidal turbine foil fatigue (Mendeley pt4w8j9zb5): the record says
    CC BY 4.0, but the summary document in it is marked "confidential &
    proprietary";
  - C45 turning (Mendeley y89s8vn8r4): short, box-shaped 50 Hz force traces;
  - Landmark 5.68 MW gas turbine (Mendeley 6w3vy3ybhg): a hand-copied
    hourly operator log with transcription errors;
  - DTU FE8 bearing (doi:10.11583/dtu.31851214): no sampling rate or units,
    timestamps that contradict the file spacing;
  - DC-link capacitor (ScienceDB j00186.00267): two short captures with
    unnamed channels;
  - the Ferrara bearings Part 1 (solid 7z archives) was not fetched.
- **Conversions.** TDMS files (npTDMS, or the reader's own seek-based TDMS
  reader), Excel workbooks (calamine), RAR and 7z archives (bsdtar) and
  MATLAB files were converted or unpacked once before reading where
  needed, with packages run outside the project environment. To rebuild a
  source, the raw data must be downloaded and converted again as its
  reader's docstring says.
- The raw downloads (about 70 GB in `D:\Basin\claude_scratch\cps_raw`)
  were deleted after the build.

### Drone and welding datasets, added on 2026-12-22 (collection `real_add_v6_drone_welding`)

Six datasets were compared as possible validation sources on 2026-12-22. ALFA
went into the validation set `val_add_v5` (next section). The user chose two
of the others for training: every table of euROBIN and a few hundred of the
tandem welding.

| Dataset | Record | Licence | What it is | Tables |
|---|---|---|---|---:|
| euROBIN Nancy Competition Flight Dataset | Zenodo 14978353, version 2025.03 | CC BY 4.0 | 52 flight recordings of a delivery drone with two arms at a robotics competition: turn rates, vibration, height, speed, acceleration, battery voltage, motor outputs; 0.1 s | 233 |
| Tandem-GMAW | Zenodo 21824586, version v2.0.0 | CC BY 4.0 | arc current and voltage of 30 welds on five steel workpieces (25 with two wires, five single-wire root passes), pulsed and short-circuiting modes; 10,000 values per second | 330 |

The collection: `data/01_real_tables/real_add_v6_drone_welding`, 563 tables,
0.98 million rows, at most five covariates per table. The readers are in
`src/01_data_generation/real_drone_welding_sources.py`.

- **euROBIN:** every flight whole, cut to the time the motors run plus five
  seconds either side, on an even 0.1 s grid. The motor outputs and the
  throttle are covariates only, never the forecast column.
- **Tandem welding:** eight pieces spread over each weld, at the recorded
  rate, from the part where the arc burns. The robot, power-source, surface
  scan and video files are not used.
- The raw downloads were deleted; the converted recordings are in
  `D:/Basin/claude_scratch/val_new/<source>/tables`.

### Validation sources of BasinNext, added on 2026-12-16 (not for training)

Found while looking for public recordings that resemble two NASA datasets
on which BasinNext trailed Timestral: `battery_hirf` (a drone's battery in
flight) and `mosfet_aging` (power transistors switching). They are used
only to choose between BasinNext checkpoints and inference settings, in the
validation sets `data/05_benchmarks/val_add_v3` and `val_add_v4`, and must
stay out of every training collection: a validation source that is also
trained on no longer says anything about unseen data.

Licences were read from each record's DataCite metadata (the DOI), and
every readme or licence file that came with the data was searched for
licence text; none contradicts its record. The drone downloads are kept in
`D:\Basin\claude_scratch\val_new\<source>\raw` and read with
`experiments/neon/read_drones.py`. The power-electronics archives were
downloaded by the user into `data/00_public` and are read with
`experiments/neon/read_power.py` (both run with `python -I`). Cases are
drawn as NASA draws the cases of the dataset each source stands in for:
only the history lengths and covariate counts of the NASA cases are used,
never their values (`experiments/neon/build_val_add_v3.py`).

| Dataset | Where from (what was fetched) | What it is | Source name | Cases |
|---|---|---|---|---|
| Drone onboard multi-modal sensor dataset (KIOS, University of Cyprus) | Zenodo 13682870, version 1 | 20 DJI M300 flights at 10 Hz: battery voltage and current, motion, wind | `kios_m300` | 232 |
| The same with feature-based visual odometry (KIOS) | Zenodo 15089283, version 1 only (version 2 mixes in synthetic flights) | 18 flights as above, plus the speed and voltage of the four motors | `kios_m300_vo` | 131 |
| Package delivery VTOL drone (Carnegie Mellon University) | KiltHub 21997787, `flights.zip` and `parameters.csv` | 75 flights at about 5 Hz, put on a 0.2 s grid: battery, wind, position | `cmu_vtol` | 184 |
| Package delivery quadcopter, DJI M100 (Carnegie Mellon University) | KiltHub 12683453, the flight files | 197 flights at 5 Hz (9 ground tests left out) | `cmu_m100` | 265 |
| Surge-current tests of modern power transistors (Imperial College London, University of Patras) | Zenodo 14024651, `ENRICH_EXD_001_v1.0.7z` in `data/00_public` | 876 DC, AC and switching captures of nine transistors, 3 or 4 channels | `surge_transistors` | 300 |
| GaN double-pulse calibration captures (Tsinghua University) | Zenodo 23397156, `GaN_Calibration_Waveforms.zip` and `GaN_Data_and_Code.zip` in `data/00_public` | Vgs, Vds, Is and IL at 0.08 ns; every 50th point kept | `gan_dpt_s50` | 300 |

Added on 2026-12-22, in `data/05_benchmarks/val_add_v5` (every case of
`val_add_v4`, unchanged, plus this source). It must stay out of every
training collection too:

| Dataset | Where from (what was fetched) | What it is | Source name | Cases |
|---|---|---|---|---|
| ALFA, UAV fault and anomaly detection (Carnegie Mellon University) | KiltHub 12707963, version 1, `processed.zip` | 44 fixed-wing flights with engine or control-surface faults, on a 0.1 s grid: attitude, speed, acceleration, pressure (battery not recorded) | `alfa` | 933 |

Notes:

- **Licences.** All seven are CC BY 4.0 on their records.
- **The GaN record has three licences.** Its `LICENSES.md` puts the
  authors' data (among it the `Calibration_Waveforms/` CSVs, the only files
  read) under CC BY 4.0, the authors' code under MIT, and excludes
  third-party material (an Infineon/GaN Systems device model, MATLAB and
  others; see its `THIRD_PARTY.md`). No code and nothing third-party is
  used. The record asks that the credit name the three authors and the
  paper title, link the record and the licence, and say what was changed;
  the credit line in ATTRIBUTIONS.md does that.
- **Not NASA's.** `battery_hirf` is NASA's own drone battery set and
  `mosfet_aging` NASA's thermal overstress set; these are other
  laboratories' drones and transistor tests.
- **Copies.** The validation sets hold pieces of these recordings, so
  publishing `val_add_v3` or `val_add_v4` needs the credit lines in
  ATTRIBUTIONS.md.
- **Checked and left out:** the Oak Ridge SNS converter pulses ("Real
  Electronic Signal Data from Particle Accelerator Power Systems for
  Machine Learning Anomaly Detection", Mendeley kbbrw99vh8, version 5,
  CC BY 4.0, downloaded by the user into `data/00_public`): about 7 from
  both NASA datasets on the 56 descriptors, against 1.6 within
  `battery_hirf`, so too unlike them. Its labels are stored as pickle files
  and were not read. A coarser cut of the GaN captures (every 125th point,
  `gan_dpt_s125`) was farther from both and is not used either.

### Operational sensor benchmark, added on 2026-12-20 (stage 17, not for training)

Sixteen public recordings of machines and energy systems that form the
second held-out benchmark (`src/17_operational_benchmark`,
`docs/benchmark_results/OPERATIONAL_BENCHMARK.md`). They were found in a
search on 2026-12-17 that took every dataset meeting four rules: real
measurements, a CC BY 4.0 or CC0 licence, no NASA data, and no overlap with
the training collections or validation sets. They are a test set only and
must stay out of every training collection and validation set.

Licences were confirmed on 2026-12-20 from each record's DataCite
`rightsList` and, for Zenodo, from the record API. Every readme or licence
file that came with the data was searched, and none contradicts its record.
The downloads are kept untouched in `D:\Basin\ops_raw\<dataset>` (junction
`data/05_benchmarks/OPS`). No code that came with them was run.

| Dataset | Record | Licence | Name in the benchmark | Cases |
|---|---|---|---|---:|
| Spindle vibration and current of a CNC vertical machining centre | Zenodo 21608174 | CC BY 4.0 | `sanji_spindle` | 56 |
| Industrial CNC machining (turning): spindle speed, drive torque, electrical power | Zenodo 25184961 (machine-signal CSVs only) | CC BY 4.0 | `emco_turning` | 40 |
| Process and quality data for reamed bores in C45 steel | Zenodo 23216364 | CC BY 4.0 | `reamed_bores` | 400 |
| Process and condition monitoring of a bearing ring grinder (AB SKF, Luleå University of Technology) | SND, doi:10.5878/331q-3p13 (147 of the TDMS files) | CC BY 4.0 | `skf_grinder` | 400 |
| Milling dataset QIT-CEMC: end mill in Ti6Al4V | figshare 27323346 (24 of 68 cycles) | CC BY 4.0 | `qit_ti_milling` | 400 |
| Micro gas turbine (KIT) | RADAR4KIT, doi:10.35097/sljiahifxvfdkmec | CC BY 4.0 | `kit_gas_turbine` | 82 |
| Centrifugal pump dataset: three 110 kW pumps | Zenodo 18479728 | CC BY 4.0 | `cira_pumps` | 62 |
| Hydropower turbine friction monitoring: two Kaplan turbines | SND, doi:10.5878/4q73-hp36 | CC BY 4.0 | `kaplan_hydro` | 67 |
| Motor test bench with induced faults (University of Kassel) | DaKS, doi:10.48662/daks-13 | CC BY 4.0 | `kassel_motor_bench` | 365 |
| Accelerated degradation of a two-stage planetary gearbox | Zenodo 24981437 (368 of 3,132 records) | CC BY 4.0 | `planetary_gearbox` | 361 |
| Rotor bar breakage from a fatigue test (University of Cambridge) | Apollo, doi:10.17863/CAM.45157 | CC BY 4.0 | `rotor_bar_fatigue` | 400 |
| Endurance test of a BLDC aircraft actuator (REPRISE project) | Mendeley, doi:10.17632/m58bdhy2df.2 | CC BY 4.0 | `reprise_actuator` | 400 |
| Real-road cell-level data of a 13S4P e-bike battery pack | Zenodo 24138446 | CC BY 4.0 | `ebike_pack` | 97 |
| Reused EV batteries in second-life storage (RISE) | Zenodo 17287096 | CC BY 4.0 | `rise_second_life` | 400 |
| Multi-year field measurements of home storage systems (RWTH Aachen) | Zenodo 12091223 (systems 05, 12, 13, 18 of 21) | CC BY 4.0 | `rwth_home_storage` | 400 |
| Three-year operational data of an office building (LBNL Building 59) | Dryad, doi:10.7941/D1N33Q | CC0 1.0 | `lbnl_building59` | 400 |

Notes:

- **Credit.** Fifteen are CC BY 4.0 and need the credit lines in
  ATTRIBUTIONS.md whenever their cases or results are published; Building 59
  is CC0 and asks for nothing.
- **Kassel motor bench.** Its readme also asks that the paper by Botache et
  al. (ACSOS 2021) be cited; ATTRIBUTIONS.md names it.
- **Not NASA's.** None of the sixteen is NASA data or a copy of it.
- **Checked and left out:** MU-TCM face milling (Mondragon,
  doi:10.48764/3hdp-gf23, CC BY 4.0; the repository was down on
  2026-12-20), BEV energy dynamics of a Tesla Model Y (KU Leuven,
  doi:10.48804/8KPDTW, CC BY 4.0; behind a university login), an ammonia
  screw compressor (Zenodo 24974927; files access-restricted) and the ZTBus
  trolley buses (licence not confirmed).

### IND-Eval (stage 12)

IND-Eval as a whole is Apache 2.0 (Cognite). Each source keeps its own
licence. The licences below are from IND-Eval's own notice per source
(`raw/<source>/LICENSE` at release v0.1.3) and were checked against the
original publisher where the last column says so.

| Source | Licence | Checked at the publisher |
|---|---|---|
| 3W | CC BY 4.0 for the data | Yes, petrobras/3W on GitHub |
| Electricity | CC BY 4.0 | No (UCI dataset 321) |
| Mesa del Sol | CC0 1.0 | Yes, Dryad |
| MetroPT-3 | CC BY 4.0 | Yes, UCI |
| NEATS | CC BY 4.0 | Partly, see below |
| PRONTO | CC BY 4.0 | Yes, Zenodo |
| Solar | US government work | No |
| Tablet compression | CC BY 4.0 | Yes, figshare |

- **3W.** IND-Eval's notice says Apache 2.0. Petrobras's own repository says
  the code is Apache 2.0 and the data files are CC BY 4.0. Both allow
  training; credit Petrobras either way.
- **NEATS.** The Australian regulator's website licenses its material as
  CC BY 4.0 "save for content supplied by third parties". The drilling
  records were originally submitted by the well operators and are published
  by the regulator. IND-Eval treats them as CC BY 4.0 and redistributes them.
  This is the one IND-Eval source with a small remaining doubt.
- **Solar.** The values are simulated plant output, not measurements.
- **What is on disk** is IND-Eval's evaluation windows (a history and the
  values that follow), not the full original recordings. The originals are
  much longer and would have to be downloaded from the publishers for
  training at scale.
- **ETT** is a ninth IND-Eval source. It is not in the download, because its
  licence does not let IND-Eval redistribute it.

### Stage 11

**Micromill continuous caster** (`benchmarks/micromill-caster`). Carnegie
Mellon University, KiltHub. Both the README shipped with the data and the
KiltHub record state CC BY 4.0.

Stage 11 also uses the CATS dataset and the UCR anomaly archive. They were
not part of this check.

## Which column is the target

"Target" here means a column the source itself designates as the one to
predict. Many of these datasets were published for fault or attack detection
and designate labels, not a forecasting target. Label columns say when
something was wrong; they are not sensor readings and should be used neither
as a target nor as a covariate.

### `data/00_public` and stage 11

| Source | Designated target | Label columns (not sensors) | Other columns |
|---|---|---|---|
| MetroPT-3 | None in the file. IND-Eval forecasts `TP2`, `TP3`, `H1`, `Motor_current`, `Oil_temperature` | None in the file; the four air-leak periods are listed in the paper | 10 further columns, 8 of them on/off signals (`COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`, `Caudal_impulses`) |
| Kelmarsh ERA5 | None | None | 7 weather columns. `windspeed_ms`, `winddirection_deg` and `rho_kgm-3` are computed from the other four |
| ETT | `OT` (oil temperature), named as the target by the authors | None | 6 load columns (`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`) |
| BATADAL | None | `ATT_FLAG` (attack; in dataset 04 the value -999 means unlabelled) | 7 tank levels `L_*`, 12 flows `F_*`, 12 pressures `P_*`, 12 on/off states `S_*` |
| SKAB | None | `anomaly`, `changepoint` (valve files only) | 8 sensors |
| Tennessee Eastman | None | `faultNumber`; `simulationRun` and `sample` are identifiers | 41 measurements `xmeas_1`–`xmeas_41` and 11 controller outputs `xmv_1`–`xmv_11` |
| Micromill caster | None | None | 22 sensors and `Time (s)` |

Remarks for building datasets:

- **ETT** is the only one of these with a designated forecasting target.
- **Tennessee Eastman**: the 11 `xmv` columns are what the controllers set,
  so they are the natural covariates; the 41 `xmeas` columns are what the
  plant does in response. The columns are named `xmeas_1` to `xmeas_41` and
  `xmv_1` to `xmv_11`.
- **Micromill caster**: the README names no target. `Pyrometer reading (K)`,
  the strand surface temperature after cooling, is the outcome the other
  sensors lead to, and `Mold level (mm)` is the controlled quantity. Casting
  speed and the water flows are operator or controller settings.
- **BATADAL and SKAB** (if used): drop the label columns, and for BATADAL
  consider leaving out the hours under attack, since the sensor values there
  are partly falsified.

### IND-Eval

IND-Eval marks every channel with a role. Read from the downloaded files:

| Source | Targets | Covariates |
|---|---|---|
| 3W | Every channel that survives cleaning, per well: pressures `P-TPT`, `P-PDG`, `P-MON-CKP`, `P-JUS-CKP`, `P-JUS-CKGL`, temperatures `T-TPT`, `T-PDG`, `T-JUS-CKP`, `T-MON-CKP`, gas-lift flow `QGL` | None |
| Electricity | `consumption_kw`, each meter a series of its own | None |
| Mesa del Sol | All 15 channels (power, voltage, frequency, temperature) | None |
| MetroPT-3 | `TP3`, `TP2`, `Motor_current`, `Oil_temperature`, `H1` | None |
| NEATS | Up to 12 drilling channels per well (`STANDPIPE_PRESSURE`, `HOOKLOAD`, `SURFACE_TORQUE`, `FLOW_OUT`, `SURFACE_WOB`, `MUD_DENSITY_IN`, `MUD_DENSITY_OUT`, `ECD`, `DOWNHOLE_ANNULAR_PRESSURE`, `SURFACE_RPM`, `BIT_DEPTH`, `ROP`) | None |
| PRONTO | 12 process responses (`Riser outlet P`, `Mixture zone P`, `Gas flow (top sep)`, `Liquid flow (top sep)`, `P topsep`, `P_3phase`, `Air P`, `Air T`, `Water T`, `Water Density`, `Water level`, `Water coalescer`) | `Air In`, `Water In`, `Air Valve`: set by the operator, known in advance |
| Solar | `power_mw`, each plant a series of its own | None |
| Tablet compression | `main_comp`, `tbl_fill`, `SREL`, `stiffness`, `ejection` | None. `tbl_speed` and `fom` exist in the original data and are not in IND-Eval's files |

PRONTO is the only IND-Eval source with covariates. Everywhere else every
channel is a target, so "one target, the rest covariates" has to be chosen
by us; the source gives no preference.

## What was checked and how

- Licence fields were read from the publishers' own records: GitHub (ETT,
  SKAB, 3W), Zenodo (Kelmarsh, PRONTO), Dryad (Mesa del Sol), figshare and
  KiltHub (tablet compression, caster), Harvard Dataverse and Kaggle
  (Tennessee Eastman, SKAB), the UCI page (MetroPT-3), batadal.net and
  nopta.gov.au.
- Not checked at the publisher: Electricity (UCI 321) and NREL Solar. Their
  licences are as IND-Eval states them.
- Column names were read from the files in `data/00_public`,
  `benchmarks/micromill-caster` and `benchmarks/IND-Eval/data`, except for
  Tennessee Eastman.
- The other files in `data/00_public` (energy, ride sharing, cloud metrics,
  the small classic series and others) are not covered.
- Licences can change. The check is of the versions online on 2026-11-29,
  not necessarily of the versions that were downloaded earlier.

## Sources

- MetroPT-3: <https://archive.ics.uci.edu/dataset/791/metropt+3+dataset>
- Kelmarsh: <https://doi.org/10.5281/zenodo.7212475>
- ETT: <https://github.com/zhouhaoyi/ETDataset>
- BATADAL: <https://www.batadal.net/data.html>
- SKAB: <https://github.com/waico/SKAB>,
  <https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab>
- Tennessee Eastman: <https://doi.org/10.7910/DVN/6C3JR1>,
  <https://www.kaggle.com/datasets/averkij/tennessee-eastman-process-simulation-dataset>
- IND-Eval: <https://huggingface.co/datasets/cognitedata/IND-Eval>
- 3W: <https://github.com/petrobras/3W>
- Mesa del Sol: <https://doi.org/10.5061/dryad.fqz612jzb>
- NEATS: <https://public.neats.nopta.gov.au>, <https://www.nopta.gov.au/copyright.html>
- PRONTO: <https://doi.org/10.5281/zenodo.1341583>
- Tablet compression: <https://doi.org/10.6084/m9.figshare.c.5645578.v1>
- Micromill caster: <https://doi.org/10.1184/R1/33432847.v1>
