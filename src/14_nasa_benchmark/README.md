# Stage 14: NASA prognostics benchmark

Plain forecasting on real measurements from the
[NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/):
batteries, bearings, a milling machine, turbofan engines, power transistors,
capacitors, composite coupons and riveted aluminium joints, most of them run
until they fail.

None of this data was used to design the synthetic training or annealing data.
That is the point of the stage: the operational reference data of stages 11
and 12 inspired the annealing generator and can no longer serve as a test.
**Keep it that way: do not look at these series when changing the generator.**

## The three steps

```
python src/14_nasa_benchmark/convert_nasa.py     # raw downloads -> standard tables (CPU, ~35 min)
python src/14_nasa_benchmark/nasa_cases.py       # tables -> cases (CPU, ~2 min)
python src/14_nasa_benchmark/nasa_benchmark.py   # run and score the models (GPU, in WSL)
```

| Step | Reads | Writes |
|---|---|---|
| `convert_nasa.py` | `data/05_benchmarks/NASA/<n>. <name>/` (the downloads, never changed) | `data/05_benchmarks/NASA_processed/tables/<dataset>.parquet`, `catalog.json` |
| `nasa_cases.py` | the tables | `NASA_processed/cases.parquet`, `prepared.json` |
| `nasa_benchmark.py` | the cases | `results/model/nasa_benchmark/<run>/` |

Options of the last step: `--models basin naive ...`, `--limit 66` (an even
subset as a trial, written under `trials/`), `--resume RUN` (finish a run or
add models to it), `--rescore RUN` (score saved forecasts again, no model
run). A run of only `naive holtwinters autotheta autoarima` needs no GPU and stays on
Windows.

To score new Basin weights against the other models without running those
again:

```
python src/14_nasa_benchmark/nasa_benchmark.py --models basin --reuse
```

This runs only the models after `--models`, in a new run folder. The
forecasts of the other configured models are copied from the latest scored
full run on the same cases. To take them from a particular run, add its
folder name: `--reuse 20261207T205641Z_epoch3_step1461756`. The scores are
then made over all models together, as in a full run.

- **Which weights.** Basin's weights are found through `paths.training` in
  the configuration. For weights made elsewhere, such as by an annealing
  experiment, give that experiment's configuration:
  `--config results/model/annealing/<experiment>/config.json`. A run warns
  when Basin's weights are the same as in the run it copies from.
- **Times are reused too.** The copied forecasts keep the times measured in
  that earlier run. A message warns when it ran on another machine.
- **Where it shows.** `run.json` and the leaderboard say which models were
  copied and from which run.
- **The earlier run is not changed.**
- **The cases must be the same.** A run on other cases (after
  `nasa_cases.py` or `--add`) is refused. Use `--extend` for that.
- **Why this is sound.** Between round 1 and round 2 the other models gave
  the same forecasts on the same cases. They were identical except for
  Chronos-2, where GPU rounding changed a case's MASE by at most 0.03.

Extra packages: `h5py` (the capacitor files are HDF5) and `statsforecast`
(`uv pip install -e .[nasa]`; statsforecast 2.1 asks for pandas < 3, which
the project overrides in `pyproject.toml`: its AutoTheta and AutoARIMA work
with pandas 3). The IMS bearing download is a 7z archive of RAR
archives; it is unpacked with `tar.exe`, which Windows ships (bsdtar; on
Ubuntu the package `libarchive-tools`).

## The standard format

Every download has its own layout: MATLAB structures per charge cycle, HDF5
matrices, one text file per second of vibration inside nested archives.
`nasa_sources.py` has one reader per dataset; all of them produce the same
thing, a **table**: measurements of one physical unit in time order, one row
per moment, one column per sensor, no value missing. `nasa_tables.py`
describes the Parquet layout (one row group per table: name, dataset, kind,
unit, step, source file, column names, values).

A table is one of three kinds:

| Kind | What a row is | Examples |
|---|---|---|
| continuous | one moment of an uninterrupted log | a milling cut at 250 Hz, a flight at 10 Hz, a battery on the stand |
| trend | one burst or one operating cycle, summarised | root mean square of each second of bearing vibration; one flight of an engine |
| waveform | one point of a single burst at full rate | 1 s of vibration at 20 kHz; one switching period of a transistor |

Choices made in the conversion:

- **Uneven logs go on an even grid.** The battery stands logged every second
  during load changes and every minute during rests. Rows within a grid step
  are averaged, empty steps are interpolated between their neighbours, and
  where the log pauses for longer the table is cut in two: nothing is invented
  across a real gap.
- **Bursts become trends.** The bearing rigs and the capacitor rig recorded a
  short burst every few seconds or minutes. Stitching bursts together would
  not be a time series, so each burst gives one row of statistics (the trend),
  and a few bursts per unit are kept whole (waveforms).
- **Not time series, left out:** impedance spectroscopy sweeps (batteries,
  capacitors), source-meter characterisation curves (IGBT), X-ray images and
  strain files in an undocumented binary format (composites), the on-board
  health monitor's own predictions (HIRF), remaining-life labels (turbofan),
  the simulation's virtual sensors and health parameters (N-CMAPSS),
  the programmed load profiles and the crack-length readings (lap joints),
  and the truncated copies of the FEMTO test bearings.
- Columns that repeat another column value for value are dropped, and rows
  with missing values cut a table into its complete stretches.

| Dataset (NASA number) | Tables | Rows | What is in it |
|---|---|---|---|
| CFRP composites (2) | 315 continuous, 432 waveform | 15.7 M | strain gauges under fatigue load; Lamb-wave sensor responses (2,000 points at 1.2 MHz) with the actuator burst as companion |
| Milling (3) | 167 continuous | 1.5 M | spindle current, vibration, acoustic emission; 9,000 points at 250 Hz per cut |
| Bearings, IMS (4) | 10 trend, 48 waveform | 1.0 M | three run-to-failure tests; RMS and kurtosis per 10 minutes; whole 1 s recordings at 20 kHz |
| Battery aging (5) | 34 continuous | 3.8 M | voltage, current, temperature of a cell over all its charge and discharge cycles, 10 s grid |
| Turbofan, C-MAPSS (6) | 777 trend | 0.2 M | one row per flight, 3 settings and 21 sensors per engine (simulated); 639 engines are too short |
| IGBT aging (8) | 11 continuous, 38 waveform | 0.5 M | voltages, currents, temperatures during thermal overstress; switching transients |
| Bearings, FEMTO (10) | 17 trend, 204 waveform | 0.5 M | RMS, kurtosis and temperature per 10 s; whole 0.1 s recordings at 25.6 kHz |
| Randomized battery usage (11) | 3,463 continuous | 33.1 M | voltage, current, temperature of 28 cells over months of random load, 10 s grid |
| Capacitor stress (12) | 1,259 trend, 276 waveform | 2.2 M | mean, minimum and maximum of each charging capture (every 2 min); whole captures |
| MOSFET aging (13) | 103 continuous, 414 waveform | 2.3 M | supply, drain-source voltage, drain current, two temperatures every 0.4 s; switching transients |
| HIRF battery (15) | 53 continuous | 1.3 M | 53 flights of an electric model aircraft: motor speed, pack voltages, currents, temperatures at 10 Hz |
| Small satellite power (16) | 16 continuous | 0.1 M | two battery packs (two cells in series) under a small satellite's load profile: voltage and current at 1 Hz, 26.5 h and 2.2 h, cut into tables of 2 hours; the temperature channel had no sensor |
| Turbofan in flight, N-CMAPSS (17) | 396 continuous | 3.9 M | whole flights at 1 Hz, 4 per engine from its first to its last (99 engines, simulated on real flight profiles): 4 flight conditions and 14 measured sensors; file DS08d cannot be read (32 bytes short in NASA's download, damaged index) |
| Lap joint fatigue cracks (18) | 47 waveform | 0.2 M | Lamb waves through riveted aluminium lap joints while a fatigue crack grows (8 specimens, the PHM Society's 2019 data challenge): actuator excitation and received signal, 4,000 points at 20 MHz per measurement; of the two repetitions of each measurement (correlation 0.97) the first is used |

`catalog.json` holds the same per dataset, with every column name and the
reader's notes.

**Where to get the datasets the repository page does not offer.** For some
datasets (14, 16, 18, 21) the repository page gives no download but asks
for an e-mail, which did not get the data. NASA's open data portal has three of
them for direct download (checked 2026-12-07):

| Number | Dataset page | File, saved as |
|---|---|---|
| 14 | [data.nasa.gov/dataset/capacitor-electrical-stress-2](https://data.nasa.gov/dataset/capacitor-electrical-stress-2) | [EOS_DataSet.zip](https://data.nasa.gov/docs/legacy/EOS_DataSet.zip) in `14. Capacitor Electrical Stress-2/` |
| 16 | [data.nasa.gov/dataset/small-satellite-power-simulation](https://data.nasa.gov/dataset/small-satellite-power-simulation) | [16.Small_Satellite_Power_Simulation.zip](https://data.nasa.gov/docs/legacy/ames/16.Small_Satellite_Power_Simulation.zip) in `16. Small Satellite Power Simulation/` |
| 18 | [data.nasa.gov/dataset/fatigue-crack-growth-in-aluminum-lap-joint](https://data.nasa.gov/dataset/fatigue-crack-growth-in-aluminum-lap-joint) | [PHMDC2019_Data.zip](https://data.nasa.gov/docs/legacy/PHMDC2019_Data.zip) (the PHM Society's 2019 data challenge) in `18. Fatigue Crack Growth in Aluminum Lap Joint/` |

The PHM Society's copy of number 18 (`phm-datasets.s3.amazonaws.com`) refuses
downloads. Number 21 (Accelerated Battery Life Testing) could not be found
online.

Not in the benchmark: Capacitor Electrical Stress-2 (number 14). Its
download holds only 11 readings of ESR and capacitance change per
capacitor, far too short for a case.

## The cases

A case is one request to a model: the last 64 to 2,048 points of one sensor,
up to five other sensors of the same table over those same points, and the
112 points that follow, which are scored.

- **Windows of one table never overlap.** A long table gives up to 12
  windows; what is left of the table is spread evenly between them.
- **Context lengths** 128, 256, 512, 1,024 and 2,048 are taken in turn, in an
  order drawn per table. A table too short for 128 + 112 points (most
  turbofan engines) gets one window with 64 points of context.
- **The target** is drawn at random among the sensors that move in the
  context: at least 5% of the steps must change the value, to at least 8
  different values. Settings, saturated gauges and gauges that flip between
  two converter levels are not forecast.
- **Covariates**: up to five other sensors of the table that move at all,
  drawn at random, given for the context only. No model gets future values.
  Basin, Chronos-2, Chronos-3 and Timestral use them. TimeH2O takes covariates only with
  their future values, and the four classical models have no use for
  past-only covariates: these five see the target alone.
- **At most 400 cases per dataset**, shared fairly between the physical units
  and the kinds of table, so that one battery with many log gaps or the many
  waveforms do not crowd out the rest.

That gives 4,985 cases (400 per dataset; 223 for IGBT, 126 for the small
satellite, 236 for the lap joints). All draws are seeded;
`prepared.json` records the counts and the checksum of `cases.parquet`, and
every run records which cases it used.

A dataset added later gets its cases with `nasa_cases.py --add`: the cases
already prepared stay as they are, row for row, and the new dataset's cases
follow them. Turbofan in flight (N-CMAPSS) was added this way on 2026-11-30
to the 4,223 cases of the eleven datasets before it, and the small
satellite and the lap joints on 2026-12-07 to those 4,623. Drawing everything again
gives the same cases, since every draw is seeded per table and thinning works
per dataset; only their order and numbers follow the configuration's list of
datasets instead of the order of adding (the satellite, number 16, then comes
before N-CMAPSS). A run accepts the cases in either order.

## The models

| Model | Runs on | Quantiles from |
|---|---|---|
| Basin | GPU | the model |
| Timestral, TimeH2O, Chronos-2, Chronos-3 small | GPU | the model (same revisions and cache as the holdout stage) |
| Naive (last value) | CPU | a random walk with the context's steps |
| Holt-Winters | CPU | the normal distribution of its own forecast error (the holdout stage's model) |
| AutoTheta (statsforecast) | CPU | the ends of its 20% to 80% prediction intervals |
| AutoARIMA (statsforecast) | CPU | the ends of its 20% to 80% prediction intervals |

AutoTheta is the Theta method (the M3 competition's winner) with its variant
chosen by fit: standard, optimised or dynamic, additive or multiplicative.
It needs no tuning. It is given the cycle length found in the history (the
detection Holt-Winters uses) and removes that season first only if its own
test finds one. A fit that fails is replaced by the naive forecast, and the
run records how often (`naive_fallbacks` in `run.json`).

AutoARIMA is the ARIMA model the Hyndman-Khandakar search picks: the
differencing from unit-root tests, the orders by AICc. It brings a different
family of models next to the two kinds of exponential smoothing (Holt-Winters
and Theta). It gets no season: with statsforecast 2.1.1 its seasonal search
takes about 2 s per history for a 12-point cycle and over a minute for a
24-point one, against 40 to 100 ms without. Failed fits are counted as for
AutoTheta.

Prophet was the third classical model until 2026-11-30. Without a calendar
and tuned seasons it failed badly on some cases (worse than naive overall),
so it no longer serves as a baseline.

**Every case is one call, timed by itself.** The GPU is synchronised before
and after. The first call of every input shape (context length and number of
covariates) is made once beforehand and not counted. The time covers
everything from the numbers in memory to the forecast in memory; for
the classical models that includes fitting. Batched throughput is not
measured yet.

## The scores

- **MASE** per case: mean absolute error of the 50% quantile, divided by the
  mean absolute step of the context.
- **CRPS** per case, for the quantiles: the pinball loss averaged over the
  levels 10% to 90%, times two, which approximates the continuous ranked
  probability score. This is the measure GIFT-Eval and fev-bench rank
  probabilistic forecasts by. It punishes bands that are too wide as well as
  too narrow. Here it is divided by the same step size as the MASE (fev-bench's
  "scaled quantile loss"), so a sensor with large numbers does not outweigh
  one with small numbers; a forecast without spread scores its MASE.
- **nMASE, nCRPS** per dataset: the mean over the dataset's cases, divided by
  the naive forecast's mean on the same cases. Below 1 beats naive.
- **Overall**: the geometric mean over the fourteen datasets, so each dataset
  counts the same (GIFT-Eval's aggregation, with naive in place of seasonal
  naive since the tables name no season).

`results.json` also holds GIFT-Eval's own weighted quantile loss (`wql`,
`nwql`), the share of true values between the 10% and 90% quantile, and all
scores by kind of table and by context length. `per_case.parquet` has every
score and latency of every case.

## What a run writes

`leaderboard.md` (all tables), `results.json`, `per_case.parquet`,
`forecasts/<model>.npz` (quantiles and seconds per case), `run.json`, and four
figures:

- `error_distribution.png`: each model's MASE from its easiest to its most
  difficult case.
- `error_by_difficulty.png`: each model's MASE against naive's, from the
  cases naive finds easy to those it finds difficult.
- `error_by_dataset.png`: per dataset, the easy (10th percentile), typical
  and difficult (90th percentile) case of every model.
- `latency_distribution.png`: spread of the single-call times, and the median
  by context length.

## Limits to keep in mind

- The mean MASE of a dataset is pulled by its most difficult cases (a battery
  that switches from rest to load inside the forecast). The leaderboard
  therefore also gives the median and the 10th and 90th percentile.
- Waveform cases outnumber trend cases in the bearing datasets, because a
  run-to-failure test is one table. The leaderboard has a table by kind.
- The turbofan data is simulated, and its tables are short: most cases there
  have 64 or 128 points of context.
- Battery-aging tables step from the end of one cycle to the start of the
  next (the rests were not logged), and the sampling rate of the strain
  gauges and capacitor captures is not documented.
- Trend rows of the capacitors summarise captures whose length varies; the
  capacitor trends are also fragmented, because the load voltage is missing
  in parts of the experiment.
- Two datasets are small: the small satellite has two battery packs (126
  cases, from one long log and one short one) and the lap joints eight
  specimens (236 cases). Their means are less certain than those of the
  datasets with 400 cases, yet count the same in the overall score.
