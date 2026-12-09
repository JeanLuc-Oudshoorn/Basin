# Annealing stage

A short final training phase after the main run, on a small fresh set of
tables in which chosen kinds of series (flat stretches, very smooth signals)
are more common than in the training corpus. Every experiment has its own
folders and never changes the main run's files.

The idea, a proposed first experiment, how to run and judge it, and how it is
implemented are in [docs/annealing/ANNEALING.md](../../docs/annealing/ANNEALING.md).

```powershell
uv run python src/10_annealing/build_annealing_set.py --recipe configs/annealing/flat25.json
uv run python src/03_transforming_input_data/transform.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/04_patch_indexing/index_patches.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/10_annealing/anneal.py --experiment flat25_lr1e-5
uv run python src/06_holdout_test/holdout_test.py --config results/model/annealing/flat25_lr1e-5/config.json
uv run python src/10_annealing/compare_holdout.py --experiment flat25_lr1e-5
```

| File | Purpose |
|---|---|
| `build_annealing_set.py` | draw the set of a recipe and create the experiment folder (CPU) |
| `anneal.py` | train the experiment, starting from the main run's weights (GPU, WSL) |
| `compare_holdout.py` | holdout results before and after, split by kind of point (CPU) |
| `annealing_experiment.py` | recipes, folders, derived configurations |
| `annealing_set.py` | drawing tables from the training generator in a chosen mix |
| `table_categories.py` | the rules that define `flat` and `smooth` |
| `annealing_start.py` | reading the start weights and handing them to the trainer |
| `average_weights.py` | the weights between those of two runs, as a model and as a start for another run (CPU) |
| `../01_data_generation/real_data_tables.py` | real recorded series as tables of the generators' form (CPU) |

## Tables that imitate real data

By default a set is drawn from the generator the training corpus was made
with. A recipe can instead take its tables from the second generator
(`src/01_data_generation/annealing_generator.py`), whose tables are built to
be hard to tell from real recorded series:

```json
"set": {"name": "imitation_20k", "tables": 20000, "seed": 3,
        "mix": {"standard": 1.0},
        "generator": "real_data_imitation", "acceptance": "full"}
```

With `"mix": {"standard": 1.0}` every table the generator hands over is
kept. Such tables have no missing values and are 640 to 2,056 rows long.
Everything after the set is as for any other experiment: transform, index
patches, anneal, holdout test. `configs/annealing/real_data_imitation.json`
is a recipe to start from, and `configs/annealing/imitation_smoke.json` a
tiny one that runs the whole chain in a few minutes.

The generator draws a table and keeps it or draws again, by an acceptance
test fitted to real series. `acceptance` chooses how much of that test runs:

| `acceptance` | The test | Draws per kept table | 20,000 tables | Score (10,000 tables) | Needs |
|---|---|---|---|---|---|
| `"full"` (default) | Descriptors, then a Chronos-2 embedding | 21 | about 50 minutes | 0.66 | the Chronos-2 model |
| `"descriptors"` | Descriptors only | 8 | about 17 minutes | 0.73 | nothing else |

Times are for ten worker processes on a six-core machine (`--workers 10`).
The score says how easily a classifier tells the tables from the real
series: 0.5 is not at all, and the training generator scores 0.88 to 0.95.
How it is measured is in
[docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md](../../docs/dataset_similarity/ANNEALING_GENERATOR_LOG.md).

`"full"` computes its embeddings on the processor, with the Chronos-2 model
of the holdout stage (`holdout.chronos` in the configuration). On Windows it
keeps its own copy of the model in `.cache/huggingface_windows`, downloaded
at the first use (the holdout stage's copy is made in WSL and cannot be read
from Windows). `BASIN_ANNEALING_EMBEDDING_MODEL` names another folder with
the model's `config.json` and `model.safetensors`. Ten workers hold about
4 GiB of memory together.

Without `acceptance` in the recipe, `BASIN_ANNEALING_ACCEPTANCE` decides
(`full`, `descriptors`, or `off` for no test at all: every draw is kept, and
the tables are then far easier to tell from real data).

The holdout overlap check is skipped for these sets: the holdout tables come
from the training generator, which this one cannot repeat.

The real series the generator is fitted to are the reference series of stage
13: operational data, IND-Eval and the public datasets. At present these are
also the data Basin is benchmarked on, so after annealing on such a set,
results on those benchmarks no longer measure how the model does on data it
was not tuned for.

## Real recorded series in a set

A set can also hold real data. The real series are first written once as a
collection of tables in the form the generators write (`time_index`,
`outcome`, up to six `covariate_NN` columns, at most 2,056 rows):

```powershell
uv run python src/01_data_generation/real_data_tables.py --name real_v5
```

A recipe then names the collection. All its tables are copied into the set's
folder of generated tables, so transform, patch indexing and training treat
both kinds alike:

```json
"set": {"name": "real_v5_imitation_20k", "tables": 20000, "seed": 3,
        "mix": {"standard": 1.0},
        "generator": "real_data_imitation", "real_data": "real_v5"}
```

`tables` and `mix` are about the generated tables only. With `"tables": 0`
the set holds no tables drawn from a generator.
Three recipes use the collection:

| Recipe | The set |
|---|---|
| `configs/annealing/real_data_only.json` | the real tables and nothing else; four passes |
| `configs/annealing/real_data.json` | the real tables and 2,000 basic shapes (see below) |
| `configs/annealing/real_data_and_imitation.json` | the real tables, 3,000 basic shapes and 200,000 imitation tables |

How to run the first, and what its settings mean, is in
[docs/annealing/ANNEALING.md](../../docs/annealing/ANNEALING.md#annealing-on-real-series-only).
In the set's `tables.parquet` real tables have the category `real_data`.

The collection `real_v5` of 2026-12-07 (71,999 tables, 136.7 million rows,
57 sources, 52 minutes to make; most of that is reading the largest files):

| Source | Tables | Name in `--sources` | What |
|---|---|---|---|
| Mesa del Sol | 5,745 | `mds` | IND-Eval windows, 10-second data |
| Electricity | 4,055 | `electricity` | IND-Eval windows, 15-minute data |
| 3W | 3,950 | `3w` | IND-Eval windows |
| Penmanshiel | 3,371 | `penmanshiel` | 14 turbines, 2016 to 2024, two pieces per file (a turbine in a year; 2023 is in up to four files) |
| Arc welding | 3,264 | `arc_welding` | current and voltage of 136 weld seams |
| Battery cells and packs | 3,228 | `battery_packs` | 34 cells and 6 packs, laboratory and field |
| Building meters | 3,218 | `building_meters` | Building Data Genome 2: hourly meters of 1,636 buildings and the weather of their site, two pieces per building |
| Grid battery storage | 3,023 | `grid_battery` | 12 storage systems in daily use |
| Fuel cell air system | 2,875 | `fuel_cell_air_system` | 500-hour endurance run, 85 readings a second |
| Ferrosilicon production | 2,814 | `ferrosilicon` | 18 days of a sieving machine and its process |
| End-mill wear | 2,438 | `end_mill_wear` | three tools, vibration at 64 kHz, and one row per block |
| Composite pressure vessels | 2,281 | `composite_vessel` | 10 fatigue tests at 600 Hz, and one row per cycle |
| NEATS | 2,261 | `neats` | IND-Eval windows |
| KAIST bearing | 2,233 | `kaist_bearing` | 128 hours until failure, vibration at 25.6 kHz |
| Cryogenics plant | 1,995 | `cryogenics_plant` | 233 sensors, three periods of 62 hours |
| NMC pouch cells | 1,988 | `nmc_pouch_cells` | five ageing tests over months |
| Aventa wind turbine | 1,895 | `aventa_turbine` | 18 months, once a second |
| MetroPT2 | 1,804 | `metropt2` | seven months, once a second |
| MetroPT-3 | 1,761 | `metropt3` | the whole recording |
| Hydraulic test rig | 1,693 | `hydraulic` | 17 sensors, the fast ones at ten values a second |
| Tablet compression | 1,383 | `tablet_compression` | IND-Eval windows |
| Tennessee Eastman | 1,246 | `tennessee_eastman` | 130 of the 21,000 simulated runs |
| Solar | 959 | `solar` | IND-Eval windows, 10-minute data |
| Kelmarsh | 931 | `kelmarsh` | 54 sensors of six turbines |
| Marine diesel engine | 931 | `marine_engine` | test bench, a reference run and 16 fault runs |
| Mars Express | 929 | `mars_express` | current of 33 heater power lines of the ESA spacecraft every five minutes, with the sunlight on its sides and where it points; 120 pieces over seven and a half years |
| ESA satellites | 922 | `esa_missions` | ESA Anomaly Dataset: three missions on grids of half a minute, ten minutes and three hours |
| Car engine (OBD-II) | 856 | `obd_driving` | 100 hours of driving |
| District heating | 776 | `district_heating` | 93 substations, every 10 minutes |
| Battery cycling (NCM+NCA) | 744 | `battery_cycling` | nine cells on a 30-second grid |
| Wind turbine SCADA | 644 | `wind_turbine_scada` | two turbines, every 7 to 10 seconds |
| Iron ore flotation plant | 642 | `mining_flotation` | half a year, every 20 seconds |
| Paper insulation | 639 | `insulation_discharge` | 32 specimens under high voltage until breakdown |
| Zinc-ion cells | 540 | `battery_zn_coin` | BatteryLife |
| PoliTO bearing endurance | 448 | `polito_bearing` | 223 hours of a damaged bearing |
| Battery drive cycles | 348 | `battery_drive_cycles` | two cell types in driving cycles |
| Industrial boiler | 315 | `boiler` | 30 sensors over five days |
| Lithium-ion batteries | 296 | `battery` | 140 cells, one row per charge cycle |
| CNC turning | 277 | `cnc_turning` | 62 turned parts |
| Spacecraft telemetry | 276 | `spacecraft_telemetry` | SMAP satellite and Curiosity rover: 82 channels with the commands sent |
| Sodium-ion cells | 261 | `battery_na_ion` | BatteryLife |
| Rolling mill bearing | 236 | `rolling_mill` | a bearing wearing out |
| Micromill caster | 186 | `caster` | `benchmarks/micromill-caster` |
| Gas sensor array | 173 | `gas_sensor_array` | 16 sensors, two runs of 12 hours |
| CNC mill | 160 | `milling` | 18 experiments |
| Triaxial bearing | 136 | `triaxial_bearing` | vibration along three axes |
| OPS-SAT | 130 | `ops_sat` | magnetometer and photodiodes of a small ESA satellite |
| Refinery compressor | 116 | `refinery_compressor` | 25 sensors every 15 minutes for a year |
| CALB cells | 110 | `battery_calb` | BatteryLife |
| Filter clogging | 104 | `filter_clogging` | 100 tests run to failure |
| XJTU cells | 94 | `battery_xjtu` | BatteryLife |
| BATADAL | 68 | `batadal` | without the hours marked as attacks |
| Milling robot | 62 | `robot_milling` | vibration of the tool tip, with and without a damping controller |
| Gas turbine | 54 | `gas_turbine` | hourly readings of five years |
| Splitting saw | 49 | `splitting_saw` | three sensors over ten months |
| PRONTO | 48 | `pronto` | IND-Eval windows |
| Steel works energy | 18 | `steel_energy` | a year, every 15 minutes |

How the tables are made:

- **No value twice.** A recording is cut into consecutive pieces of at most
  2,056 rows. IND-Eval's overlapping windows are first put back together
  into the stretch they were cut from; of the files for different forecast
  lengths the one that gives the longest stretch is used. Copies of a
  recording at a coarser step (hourly electricity, ETTh) are left out.
- **One outcome, up to six covariates.** The channels of a piece are dealt
  into tables at random, each channel into one table. ETT names its outcome
  (`OT`). On/off signals and operator settings (MetroPT-3's digital signals,
  BATADAL's pump states, PRONTO's inputs) are covariates only.
- **Left out of a piece:** channels that do not vary, and channels with
  fewer than half of their values as an outcome (a tenth as a covariate).
  Missing values that remain are kept, as in generated tables.

`data/01_real_tables/<name>/tables.parquet` lists for every table the source,
the stretch and rows it was cut from, and the real names of its columns.
`--sources` limits a collection to some sources. A collection is never
overwritten; a changed selection gets a new name, and a set is tied to the
content of the collection it was built from.

Left out of a collection unless `--restricted-licences` is given: ETT, the
CWRU bearings, the electric motor test bench and the production-plant data.
Their licences (no-derivatives, share-alike) could stand in the way of
publishing the model under a permissive licence; see
[docs/data_licenses](../../docs/data_licenses/README.md), which also says
where every source comes from and what it holds. Of long recordings a fixed
number of pieces is taken, evenly spread, so that no dataset gives more than
a few thousand tables.

Two sources are long recordings of one machine doing the same thing
throughout, and would fill the collection: the CWRU bearing files (2,360
pieces) and the battery cells (some 2,000 pieces on a 30-second grid). Of
each recording 60 pieces are taken, spread evenly over it
(`CWRU_PIECES`, `BATTERY_CYCLING_PIECES`).

Tennessee Eastman is one simulated plant run 21,000 times, which would be
most of the collection. Taken are 25 runs of normal operation from each of
its two such files, and 2 runs of each of the twenty faults from each of the
two files with faults (`TEP_RUNS`). Reading the largest file takes about
4 GB of memory for a moment.

Not in the collection: SKAB (licence). Licences and the credit each source
asks for are in [docs/data_licenses](../../docs/data_licenses/README.md).

## Basic shapes in a set

`"basic_shapes": 2000` in a recipe's set adds that many tables of the
simplest shapes, a third each (`src/01_data_generation/basic_shapes.py`):

| Shape | The outcome |
|---|---|
| `flat` | one value, from the first row to the last |
| `slope` | a straight line from one value to another, up or down |
| `step` | a level line, one instantaneous jump up or down, then a level line at the new value |

The training generator never makes these on their own: it builds every
series from covariates, history and noise, refuses a constant one, and its
jumps usually come in numbers, back and forth. A step here happens once and
the line never returns.

The tables have no noise and no covariates, 112 to 2,056 rows (half of them
2,056, as with the training generator), and levels and changes over several
orders of magnitude. A step lies at least a tenth of the rows from either
end. The shapes depend on `set.seed` alone. In the set's `tables.parquet`
their categories are `basic_flat`, `basic_slope` and `basic_step`.

## One-way processes in a set

`"process_curves": 22000` in a recipe's set adds that many tables of
processes that move in one direction for a long time
(`src/01_data_generation/process_curves.py`). The training generator's series
come back: cycles, jumps to and fro, noise around a level. Basin therefore
expected a rising series to turn round. On the development set it followed a
straight or bending line for some thirty points and then fell back to an
earlier level, where the other models went on; these cases carried most of
its distance to them.

The outcome of a table is a chain of stretches. Each continues where the one
before ended, or starts with a jump (a quarter of them):

| Stretch | The outcome |
|---|---|
| `hold` | stays at its level |
| `line` | a straight line |
| `approach` | settles towards a level, fast at first and ever more slowly: charging, warming up, a tank filling |
| `power` | a line that bends: growth that speeds up or levels off |
| `sigmoid` | an S between two levels |

30% of the tables are one stretch (the whole table is one curve), 25% are
two, the others three to ten; a stretch is at least 24 rows long. In a
quarter of the tables the stretches are instead levels from a list of two to
five that the process returns to (operating points), reached at once or by
settling. Noise is absent, small (at most 5% of the size of the process) or
a grid the values are rounded to. 55% of the tables have one to three
covariates: what was asked of the process (it changes where the stretches
change), a second reading of the same process, or a reading that has nothing
to do with it. Rows, levels and sizes are drawn as for the basic shapes. The
tables depend on `set.seed` alone; their category in `tables.parquet` is
`process_curve`.

`configs/annealing/process_curves.json` is the trial that showed the effect:
25,000 tables of the training generator, 22,000 of these and 3,000 basic
shapes, one epoch at a learning rate of 5e-5 from the weights after round 1
(42 minutes in all, 25 of them training). On the development set, with the
guardrails on:

| | nMASE | nCRPS | Median case against naive | Forecasts over ten times naive's error |
|---|---|---|---|---|
| Round 1 | 0.721 | 0.563 | 0.787 | 49 |
| After the trial | 0.713 | 0.550 | 0.781 | 34 |

The cases the other models forecast best gained most (those where their
error is under a tenth of naive's: Basin's nMASE went from 0.112 to 0.084,
theirs is 0.044). Cases they forecast only a little better than naive got
somewhat worse (0.881 to 0.911, theirs 0.889).

## Repeating programmes in a set, and weights between two runs

`"cycles": 15000` in a recipe's set adds that many tables of a machine that
runs the same programme again and again (`cycle_table` of
`src/01_data_generation/process_curves.py`): one shape, 8 to 1,000 rows long,
repeated without change, in three tables of ten on a line that rises, falls
or bends. The shapes are the cycles of the basic shapes (a wave, a sawtooth,
a pulse, levels, a spike, rest and activity). Noise and covariates are as for
the one-way processes; a covariate is mostly another reading that repeats
after the same number of rows with a shape of its own. Their category in
`tables.parquet` is `process_cycle`.

After the one-way processes, most of what was left of Basin's distance to the
other models on the development set lay in two sources: a hydraulic rig whose
programme is 600 rows long, and electricity meters with a daily profile of
blocks. The other models copied the programme of the day before; Basin drew a
smooth wave through it.

`configs/annealing/process_cycles.json` is the trial: from the weights of the
trial above, one epoch on 20,000 tables of the training generator, 15,000 of
these, 12,000 one-way processes and 3,000 basic shapes. It did what it was
for (the two sources gained most) and did harm elsewhere: the model now
expected a shape it had seen once to come again, as it always does in these
tables. More forecasts ran off and fewer beat naive.

The weights between the two runs keep most of the gain and little of the
harm. `average_weights.py` writes them:

```
python src/10_annealing/average_weights.py \
    --first results/model/annealing/process_curves_lr5e-5/training \
    --second results/model/annealing/process_cycles_lr5e-5/training \
    --share 0.3 \
    --output results/model/annealing/curves_cycles_030/training
```

Every weight becomes 70% of the first run's and 30% of the second's (of the
selected weights of both). The output folder holds `model.pt` for the stages
that forecast, a `latest_checkpoint.pt` that another recipe can name as
`start.checkpoint` (it has no optimizer state: a run starts from it, but
cannot be resumed from it), and `averaged_weights.json`, the record. Beside
the folder it writes a `config.json`: the second run's, with its result
folders moved there, so the holdout test and the benchmarks run on the
averaged weights like on any other experiment (`--config
results/model/annealing/curves_cycles_030/config.json`). It runs on the CPU
in under a minute. On the development set, with the guardrails on:

| | nMASE | nCRPS | Median case against naive | Forecasts over ten times naive's error | Cases better than naive |
|---|---|---|---|---|---|
| One-way processes (first run) | 0.713 | 0.550 | 0.781 | 34 | 77.0% |
| Repeating programmes (second run) | 0.712 | 0.551 | 0.779 | 49 | 75.9% |
| 30% of the way to the second | 0.710 | 0.548 | 0.777 | 34 | 77.2% |
| 50% | 0.710 | 0.548 | 0.777 | 37 | 77.0% |
| 70% | 0.710 | 0.548 | 0.776 | 46 | 76.6% |

At 30% no more forecasts run off than before and every other figure is
better than at either end; that is the one kept. Against the first run, the
cases the other models forecast best gained again (their error under a tenth
of naive's: 0.084 to 0.077), and so did every band up to those they forecast
only a little better than naive (0.911 to 0.908). Cases where they do worse
than naive lost a little (1.397 to 1.406; theirs 1.562).

A second epoch of one-way processes alone, on fresh tables, changed nothing
(nMASE 0.714): what those tables teach is learned in one epoch.

## Round 2 as the start

The trials above start from the weights after round 1, because round 2 had
scored worse on the NASA benchmark. That was a handful of runaway forecasts.
With the guardrails (`src/05_model_training/guardrails.py`) round 2 is the
better model on the development set, and the better start:

| Development set, guardrails on | nMASE | nCRPS | Median case against naive | Forecasts over ten times naive's error |
|---|---|---|---|---|
| Round 1 | 0.721 | 0.563 | 0.787 | 49 |
| Round 1, one-way processes and repeating programmes (above) | 0.710 | 0.548 | 0.777 | 34 |
| Round 2 | 0.703 | 0.543 | 0.764 | 66 |
| Round 2 without the guardrails | 0.777 | 0.594 | 0.763 | 91 |
| Round 2, one-way processes | 0.705 | 0.545 | 0.768 | 34 |
| Round 2, 50% of the way to that run | 0.702 | 0.542 | 0.764 | 43 |
| Round 2, level shifts | 0.703 | 0.544 | 0.767 | 32 |
| Round 2, 50% of the way to that run | 0.701 | 0.541 | 0.763 | 38 |

Round 2 gained where round 1 was furthest behind the other models (the
hydraulic rig, electricity meters, the fuel cell; histories of 1,024 points).
Its forecasts that run off are of one kind: after a step to a new level it
expects the level before to come back.

`configs/annealing/process_curves_round2.json` is the run on one-way
processes from round 2 (the set of `process_curves.json`, so nothing is drawn
again). It halves the forecasts that run off and costs a little everywhere
else; half of the way there, every figure is better than round 2's:

```
python src/10_annealing/average_weights.py \
    --first results/model/training \
    --second results/model/annealing/process_curves_round2_lr5e-5/training \
    --share 0.5 \
    --output results/model/annealing/round2_curves_050/training
```

### Level shifts in a set

`"level_shifts": 12000` in a recipe's set adds that many tables of a process
that moves to a new level now and then and stays there (`shift_table` of
`src/01_data_generation/process_curves.py`). They are aimed at the forecasts
of round 2 that run off: in these tables the level before a step never comes
back. A table has 2 to 16 levels; a shift is 3% to 100% of the size of the
process, up or down from the level before. In 60% of the tables every level
lasts at least 128 rows, longer than a forecast, so right after a shift the
new level is sure to stay. The process moves at once (60% of the tables),
settles towards the new level within 2 to 20 rows (25%), or overshoots it and
falls back within a few rows (15%). Noise and covariates are those of the
one-way processes; the category in `tables.parquet` is `process_shift`.

`configs/annealing/level_shifts_round2.json` is the run from round 2: 25,000
tables of the training generator, 12,000 of these, 10,000 one-way processes
and 3,000 basic shapes. Against the run on one-way processes alone it is
better on every figure, at full strength and half of the way (the two last
rows of the table), and half of the way is the model to use:

```
python src/10_annealing/average_weights.py \
    --first results/model/training \
    --second results/model/annealing/level_shifts_round2_lr5e-5/training \
    --share 0.5 \
    --output results/model/annealing/round2_shifts_050/training
```

A third each of round 2 and the two runs gives 0.701, 0.541 and 0.763 with
34 forecasts that run off: the same within what the development set can
tell apart. On the round-1 line the same tables changed nothing; that line
had fewer such forecasts to begin with. Repeating programmes on top of the
round-2 line (the set of `process_cycles.json`, 30% of the way) moved every
figure by 0.001 and is not used.

Weights between round 2 and the round-1 line above are worse than either
(nMASE 0.710 to 0.718, about a hundred forecasts that run off): 1.5 million
updates lie between the two, and the weights between them are no model.

What did not help, each tried once from the round-1 line at 30% and scored
the same way: a second epoch of one-way processes; programmes that run at
times no clock gives (the model then expects the level before a step to come
back: 63 forecasts ran off); a loss that counts
an error against the step of the series instead of its spread; standardising
the whole history with the scale at its end; a longer hold rule, or holding
the level after a single step (fewer forecasts run off, the median case gets
worse).

## Where the tables are

| What | Folder |
|---|---|
| A collection of real tables | `data/01_real_tables/<collection>/tables/` |
| What each real table was cut from | `data/01_real_tables/<collection>/tables.parquet` |
| The tables of a set: generated, real, basic shapes and one-way processes together | `data/04_annealing/<set>/generated/<date>/` |
| Which table of a set is of which kind | `data/04_annealing/<set>/tables.parquet` (column `category`) |
| The set after transform and patch indexing | `data/04_annealing/<set>/processed/`, `.../patch_index/` |

Tables of the imitation generator are drawn straight into the set's folder;
they are kept nowhere else. Real tables are copied there from their
collection.
