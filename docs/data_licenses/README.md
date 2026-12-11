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
  4zm6jh8jkd, 9.2 GB, CC BY 4.0): acoustic emission, to be opened first.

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
