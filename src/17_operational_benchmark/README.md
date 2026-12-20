# Stage 17: operational sensor benchmark

A second benchmark of real sensor recordings, independent of the NASA prognostics benchmark (stage 14). It holds
sixteen public recordings of machines and energy systems: machining, motors, pumps, turbines, a gearbox, an
aircraft actuator, batteries and a building. None of them is NASA data. None of them is in Basin's training data
or validation sets. All are licensed CC BY 4.0 or CC0.

**Use it only as a test set.** Never train on these recordings. Never choose checkpoints, data mixes or inference
settings by their scores. Once used for choosing, the benchmark stops being independent.

## Built exactly like the NASA benchmark

Only the readers are new (`sources_machining.py`, `sources_machines.py`, `sources_energy.py`, merged in
`ops_sources.py`). Everything else is stage 14's code, run unchanged through `ops_benchmark.py`:

- **Table format:** `nasa_tables.py`. A table holds one physical unit in time order, one row per moment and one
  column per sensor, with no value missing. Its kind is continuous, trend or waveform.
- **Conversion loop:** `convert_nasa.convert_dataset`. It drops repeated columns and cuts tables at missing values.
- **Case drawing:** `nasa_cases.py`, with stage 14's default settings.
  - Windows that do not overlap, at most 12 per table.
  - Contexts of 128, 256, 512, 1,024 and 2,048 points in turn; 64 for short tables.
  - A 112-point horizon.
  - A target that moves: at least 5% of steps change, with at least 8 distinct values.
  - Up to five other moving sensors of the same table as covariates, history only.
  - At most 400 cases per dataset, shared fairly between units and kinds.
- **Scoring:** nMASE and nCRPS per dataset, as for NASA. The overall score is the geometric mean over datasets.

The readers follow stage 14's conversion choices:

- Native sampling. Uneven logs go on an even grid, cut at real gaps.
- Short high-rate bursts become trend tables (RMS and kurtosis per burst over the unit's life), and a few bursts
  are kept whole as waveform tables.
- Very long logs are represented by a bounded set of evenly spread tables per unit.
- Time stamps, counters, set points, status flags, labels and derived estimates are dropped.

Each reader's docstring says what a table is and what was left out. The docstrings are copied into
`catalog.json`.

```
python src/17_operational_benchmark/convert_ops.py   # downloads -> tables (CPU, about 15 min in total)
python src/17_operational_benchmark/ops_cases.py     # tables -> cases (CPU, about 3 min)
python src/15_basin_tiny/nasa_latency.py --tag ops --cases data/05_benchmarks/OPS_processed --models ...  # in WSL
```

| Step | Reads | Writes |
|---|---|---|
| `convert_ops.py` | `data/05_benchmarks/OPS/<dataset>/` (the downloads, never changed; on this machine a junction to `D:\Basin\ops_raw`) | `data/05_benchmarks/OPS_processed/tables/<dataset>.parquet`, `catalog.json` |
| `ops_cases.py` | the tables | `OPS_processed/cases.parquet`, `prepared.json` |

## The datasets (4,330 cases)

| Dataset | Domain | Tables | Cases | Record | Licence |
|---|---|---:|---:|---|---|
| `sanji_spindle` | milling spindle over 24 tool lives: current, IMU (trend per 19 s burst) | 46 | 56 | Zenodo 21608174 | CC BY 4.0 |
| `emco_turning` | CNC turning: power and torque of six drives, spindle speed | 6 | 40 | Zenodo 25184961 | CC BY 4.0 |
| `reamed_bores` | reaming 1,980 bores with one tool: moments, axial force, torsion at 2.5 kHz | 141 | 400 | Zenodo 23216364 | CC BY 4.0 |
| `skf_grinder` | bearing ring grinder, 7 test conditions: vibration, AE, force, temperature, power | 196 | 400 | doi:10.5878/331q-3p13 (SND) | CC BY 4.0 |
| `qit_ti_milling` | end mill in Ti6Al4V over its life: force, torque, vibration, sound | 90 | 400 | doi:10.6084/m9.figshare.27323346 | CC BY 4.0 |
| `kit_gas_turbine` | 3 kW micro gas turbine: control voltage and electrical power | 8 | 82 | doi:10.35097/sljiahifxvfdkmec (RADAR4KIT) | CC BY 4.0 |
| `cira_pumps` | three 110 kW centrifugal pumps: vibration, temperatures, outlet pressure | 54 | 62 | Zenodo 18479728 | CC BY 4.0 |
| `kaplan_hydro` | two Kaplan turbines: blade-cylinder pressures, oil temperature (hourly) | 44 | 67 | doi:10.5878/4q73-hp36 (SND) | CC BY 4.0 |
| `kassel_motor_bench` | motor test bench, 38 physical channels at 100 Hz, with induced faults | 35 | 365 | doi:10.48662/daks-13 (Kassel) | CC BY 4.0 |
| `planetary_gearbox` | planetary gearbox accelerated degradation: vibration | 31 | 361 | Zenodo 24981437 | CC BY 4.0 |
| `rotor_bar_fatigue` | induction motor start-ups until a rotor bar breaks: current, temperatures | 47 | 400 | doi:10.17863/CAM.45157 (Cambridge) | CC BY 4.0 |
| `reprise_actuator` | BLDC aircraft actuator endurance: position, load, currents, temperature | 66 | 400 | doi:10.17632/m58bdhy2df.2 (Mendeley) | CC BY 4.0 |
| `ebike_pack` | e-bike 13S4P battery pack on the road: cell groups, current, temperatures | 29 | 97 | Zenodo 24138446 | CC BY 4.0 |
| `rise_second_life` | second-life storage from reused EV modules: strings, modules, cells | 215 | 400 | Zenodo 17287096 | CC BY 4.0 |
| `rwth_home_storage` | 4 home storage batteries in the field (of 21): V, I, P, temperatures at 1 s | 162 | 400 | Zenodo 12091223 | CC BY 4.0 |
| `lbnl_building59` | office building: air handlers, heat pump, zones, weather | 683 | 400 | doi:10.7941/D1N33Q (Dryad; Zenodo 5951008) | CC0 |

Licences were confirmed on 2026-12-20 from each record's DataCite `rightsList` and, for Zenodo, from the record API.
The readme and licence files that came with the data were searched, and none contradicts its record.

### What was downloaded

All of it lies in `D:\Basin\ops_raw\<dataset>\`. No code that came with a download was run.

- **Complete records:** `sanji_spindle`, `reamed_bores`, `kit_gas_turbine`, `cira_pumps`, `kaplan_hydro`,
  `rotor_bar_fatigue`, `ebike_pack`, `rise_second_life` (without its notebook), `lbnl_building59`.
- **`emco_turning`:** the machine-signal CSVs only. The three large zips hold only audio.
- **`skf_grinder`:** rings 1, 8 and 15 of each of the 7 dressing cycles of all 7 tests (147 TDMS files), read out of
  the zips with HTTP range requests. The module has a minimal TDMS reader for the contiguous little-endian layout.
- **`qit_ti_milling`:** the whole RAR (11.7 GB). 24 of its 68 cycles, spread evenly, were extracted with bsdtar.
- **`kassel_motor_bench`:** the 5-class zip, with its HDF5 arrays read via h5py (no pickles). Experiments that
  appear twice are used once.
- **`reprise_actuator`:** the whole 7z. The 11 day files were extracted, and the MATLAB v7.3 objects are decoded
  for numbers and text only.
- **`planetary_gearbox`:** 368 of the 3,132 records of the 35 GB zip, read by HTTP range requests:
  - operating point 2 of every third cycle;
  - 10 records each of operating points 1 and 3.
- **`rwth_home_storage`:** systems 05, 12, 13 and 18 (four makers, LMO/NMC, NMC, LFP).

### Caveats

- **Small datasets:** `sanji_spindle`, `emco_turning`, `cira_pumps`, `kaplan_hydro`, `kit_gas_turbine` and
  `ebike_pack` give 40 to 97 cases each, because the records are small or hold a value for long stretches. Every
  dataset still counts the same in the geometric mean.
- **`lbnl_building59`:** the authors filled gaps in the published "clean" files. Filled values are detected by
  their decimals and removed, but a few nearest-neighbour fills may remain.
- **`kaplan_hydro`:** the values are held for a full hour, so one row per hour is kept.
- **`planetary_gearbox`:** the oscilloscope has coarse resolution, so its values sit on 100 to 250 levels.
- **`rotor_bar_fatigue`:** the waveform cases (phase current) have no covariates, because each current file holds
  one channel.

### Looked at and left out

- **MU-TCM face milling** (Mondragon, doi:10.48764/3hdp-gf23, CC BY 4.0): the repository was down on 2026-12-20,
  returning database errors.
- **BEV energy dynamics, Tesla Model Y** (KU Leuven, doi:10.48804/8KPDTW, CC BY 4.0): every repository URL
  redirects to the university's login.
- **Ammonia screw compressor** (Zenodo 24974927): its files are access-restricted.
- **ZTBus trolley buses:** the licence could not be confirmed.
- Datasets outside the domain of sensor measurements of cyber-physical machines were not taken.

## Credits

- Rizwan, M. (2026). *Spindle Vibration and Current signals collected from CNC VMC using Low Cost DAQ.* Zenodo.
  doi:10.5281/zenodo.21608174. CC BY 4.0.
- Kajmakovic, A.; Werner, J. (2026). *Industrial CNC Machining Dataset with Audio Recordings, Spindle Speed, Drive
  Torque, Electrical Power, and Part Geometry.* Zenodo. doi:10.5281/zenodo.25184961. CC BY 4.0.
- Müller, B.; Unsin, S.; Schirmeier, F. (2026). *Process and Quality Data for Reamed Bores in C45 Steel* (v1).
  Zenodo. doi:10.5281/zenodo.23216364. CC BY 4.0.
- Ahmer, M.; AB SKF; Luleå University of Technology (2023). *Dataset Concerning the Process Monitoring and
  Condition Monitoring Data of a Bearing Ring Grinder* (version 2). SND. doi:10.5878/331q-3p13. CC BY 4.0.
- Wang, W. (2024). *Milling dataset (QIT-CEMC).* figshare. doi:10.6084/m9.figshare.27323346. CC BY 4.0.
- Bielski, P.; Kottonau, D. (2024). *Experimental Data for the Paper "Knowledge-Guided Learning of Temporal
  Dynamics and its Application to Gas Turbines".* KIT, RADAR4KIT. doi:10.35097/sljiahifxvfdkmec. CC BY 4.0.
- Martone, A.; Zazzaro, G. (2026). *Centrifugal Pump Dataset.* Zenodo. doi:10.5281/zenodo.18479728. CC BY 4.0.
- Sandström, L.-J.; Berglund, K.; Marklund, P.; Simmons, G. F. (2025). *Hydropower Turbine Friction Monitoring
  Dataset* (version 1). SND. doi:10.5878/4q73-hp36. CC BY 4.0.
- Botache, D. (2022). *Multivariate Heterogeneous Time Series Data for Machine-Learning-Supported Monitoring of a
  Motor Test Bench.* Universität Kassel, DaKS. doi:10.48662/daks-13. CC BY 4.0. (The readme also asks for
  Botache et al., ACSOS 2021, doi:10.1109/ACSOS52086.2021.00031.)
- Ismail, H.; Gardner, M. (2026). *Accelerated Degradation Vibration Dataset of a Two-Stage Planetary Gearbox Under
  Variable Speed and Torque Conditions.* Zenodo. doi:10.5281/zenodo.24981437. CC BY 4.0.
- Climente Alarcón, V.; Riera-Guasp, M. (2019). *Rotor bar breakage data obtained from fatigue test.* Apollo,
  University of Cambridge. doi:10.17863/CAM.45157. CC BY 4.0.
- Mazzoleni, M. et al. (2019). *Data for: First endurance activity of a Brushless DC motor for aerospace
  applications – REPRISE project.* Mendeley Data, V2. doi:10.17632/m58bdhy2df.2. CC BY 4.0.
- Nour, J. (2026). *Real-road cell-level dataset of a 13S4P e-bike battery pack.* Zenodo.
  doi:10.5281/zenodo.24138446. CC BY 4.0.
- Fast, L.; Scott, E.; Casanova, C.; MoradiKouchi, A. (2025). *Data-driven State-of-Health prediction for reused
  batteries in new applications.* RISE, Zenodo. doi:10.5281/zenodo.17287096. CC BY 4.0.
- Figgener, J.; Haberschusz, D.; Wessels, O.; Kairies, K.-P.; Bors, J.; van Ouwerkerk, J.; Sauer, D. U. (2024).
  *Data for: Multi-year field measurements of home storage systems and their use in capacity estimation.* Zenodo.
  doi:10.5281/zenodo.12091223. CC BY 4.0.
- Hong, T.; Luo, N.; Blum, D.; Wang, Z. (2022). *A three-year building operational performance dataset for
  informing energy efficiency.* Dryad. doi:10.7941/D1N33Q. CC0 1.0.

The cases are pieces cut from these recordings, some averaged or resampled as the readers describe. That sentence
is the indication of changes that CC BY asks for.
