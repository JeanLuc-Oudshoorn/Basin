# MOSFET aging: why Basin scores worst there

2026-11-29. Basin's nMASE on the MOSFET dataset of the NASA benchmark is
1.215 (Timestral 0.935, naive 1.000). This folder looks at the data, at the
cases Basin loses, and at whether the generators make the pattern behind it.
Run: `results/model/nasa_benchmark/20261129T142713Z_epoch3_step4526436`.

**Note on the benchmark.** Stage 14 is meant to stay unseen by the generator.
Looking at MOSFET data is fine. Changing the generator because of it makes the
MOSFET (and IGBT) scores less of an unseen test. If the generator is changed
along the lines below, write that down next to later NASA results.

## What the data is

42 power MOSFETs, aged by switching them while hot. The benchmark has two
kinds of table from this data.

- **Slow logs** (`mosfet_steady_logs.png`), one row per 0.4 s: supply
  voltage, drain-source voltage, drain current, package and flange
  temperature. The temperatures climb in stairs as the heater set point is
  raised, then cycle by 1-2 °C around it. Current and voltage are on/off
  pulses that the 0.4 s logging samples unevenly. The supply voltage has
  spikes, and sometimes one permanent step.
- **Waveforms** (`mosfet_switching_waveforms.png`): one oscilloscope capture
  of one switching period, 500 to 2,500 points. The gate voltage is a nearly
  noiseless square pulse: off, one sharp edge to on, on for a long stretch,
  one sharp edge back to off. The drain voltage and current follow it, with
  ringing and a slow settling after each edge. A capture holds a single
  pulse, not a train of pulses.

## Where Basin loses

| MOSFET cases | Cases | Basin | Timestral | TimeH2O-v1 | Chronos-2 | Naive |
|---|---|---|---|---|---|---|
| Slow logs, mean MASE | 202 | 7.90 | 7.62 | 7.43 | 7.78 | 8.28 |
| Waveforms, mean MASE | 198 | 4.44 | 1.85 | 2.48 | 4.58 | 1.84 |

On the slow logs all models are close. The largest errors there (MASE 100
to 370) come from heater set-point jumps inside the forecast, which no model
can see coming. Basin's gap is in the waveforms.

`mosfet_basin_worst_waveforms.png` shows the 12 waveform cases where Basin
loses most to Timestral. **Every one of them is the same shape.** The history
ends on a flat level that one sharp edge reached. Timestral keeps that level.
Basin's median steps back towards the old level within 30 to 80 points, and
its 10%-90% band covers both levels. The truth stays where it is: the
capture ends before the next edge. When the history ends exactly on the
edge, Basin treats it as a spike that decays.

Waveform cases grouped by what the history ends with (nMASE, the dataset's
mean MASE over naive's on the same cases):

| History ends with | Cases | Basin | Timestral | TimeH2O-v1 | Chronos-2 |
|---|---|---|---|---|---|
| No edge (noise, slow settling) | 94 | 0.77 | 0.76 | 0.74 | 1.02 |
| A flat level, 16+ points after the last sharp edge | 100 | **2.93** | 0.98 | 1.13 | 2.70 |
| An edge in the last 16 points | 4 | 3.19 | 1.60 | 3.58 | 4.39 |

Without the edges, Basin is level with Timestral. On a level reached by one
sharp edge, Basin is three times worse than naive. Chronos-2 has the same
weakness.

**The weakness is not specific to MOSFET.** On the other ten datasets
there are 482 cases whose history ends flat after a sharp edge. On those
Basin scores 0.99 against Timestral's 0.90, and its median case MASE is 1.8
times Timestral's. On the 3,261 cases without an edge the two are level
(0.93 and 0.92). MOSFET has by far the most of these cases, and its plateaus
are the cleanest: the gate signal steps by 15 V with a few millivolts of
noise.

With a strict test (one edge, flat on both sides, in the last 128 points)
57 MOSFET cases qualify. Leaving them out moves Basin's MOSFET nMASE from
1.215 to 1.047 and Timestral's from 0.935 to 0.905. Those 57 cases are
about 60% of the gap.

Two things in the slow logs are **not** behind the gap:

- Basin's forecasts do not run away from the history's range more often than
  the others' (0.2% of points, against 0.2% to 0.3%).
- Most sensors are close. Package temperature is the exception: 0.93 for
  Basin against 0.75 for Timestral, from forecasts that drift down from a
  temperature cycling around a set point (the bottom left of
  `mosfet_basin_worst_logs.png`). That is a second, smaller gap that this
  folder does not explain.

## Do the generators make this pattern?

`step_hold_check.py` takes every history of 128 points that is one step and
hold: one level, one sharp edge (at most 3 points wide) to a level held for
16 points or more, both levels flat (spread under 10% of the step). It then
checks whether the next 112 points go back to the old level. The real tables
are scanned every 32 points. For the generators it scans the stored
512-point target windows of the realism trials and of the annealing
generator, about 10,000 tables each.

![Share of histories that are a step and hold, and how often they go back](step_hold_real_vs_generators.png)

| Source | Step-and-hold histories | Of those, go back within 112 points |
|---|---|---|
| MOSFET waveforms | 13.8% (5,552) | 4.9% |
| IGBT waveforms | 7.7% (833) | 0% |
| Generator Basin was trained on (`baseline_s1`) | 1.1% (1,095) | 37% |
| Same, second sample (`baseline_s2`) | 1.1% (1,062) | 36% |
| Main generator after the realism loop (`final_s1`) | 1.0% (947) | 37% |
| Annealing generator (`b_full10000`) | 1.2% (1,073) | 35% |

The pattern is in the generators, but it is rare there, and it means
something different.

- **It is rare.** A clean step and hold is 12 times less common in the
  generators' tables than in the MOSFET waveforms. The cleanest form
  (spread under 0.3% of the step, like the gate signal) is about 0.1% of the
  generator's histories.
- **The generators' steps go back.** After a step and hold, the generators'
  series return to the old level within 112 points in 35% to 37% of cases,
  typically after 33 to 38 points. Real switching captures almost never do.
  This explains Basin's forecasts. A model trained on these odds should put
  a third of its probability on going back, and a band that covers both
  levels is what that looks like. On flat plateaus, where the MASE scale is
  tiny, that band and the median's drift towards the old level cost a lot.
- **Neither the realism loop nor the annealing generator changed this.**
  Their share and their return rate are those of the generator Basin was
  trained on. The annealing generator was fitted to the old reference data,
  which has few such shapes.

Why the generator's steps go back, from reading
`src/01_data_generation/scm_generator.py`: the hidden drivers that make
sharp on/off changes are all excursions that end. The switch driver (in 30%
of the tables) is `alternating` (on for 20-200 points, off for 5-80),
`long_dwell` (on and off for a fraction of the table each) or
`single_episode` (on, then off again). The process driver is idle, rise,
active, fall, idle. None makes "one edge to a new level that then stays",
the case of a gate that has switched or a supply that was turned up. The
newer `held_value` and `staircase` patterns hold levels, but with noise and
settling, so few of their steps pass as clean steps.

## What could close the gap

Ranked by how directly they target the measured cause. None of them is tested.

1. **Make persistent steps in the generator.** Add a driver that makes one
   clean step (or a few far apart) to a new level that stays for the rest of
   the table, with little noise. Also let `long_dwell` switch phases outlast
   the table. Aim for clean step-and-hold histories that mostly do not go
   back. This is the cheapest test: draw a sample and rerun
   `step_hold_check.py` before any training.
2. **Make single pulses with ringing and settling.** Add on/off switching
   events with overshoot, ringing and an exponential settling on companion
   channels (the drain voltage and current), at waveform resolution.
3. **Measure the effect after the next training or annealing run.** Score
   the 582 NASA cases whose history ends flat after a sharp edge separately,
   and check that the 3,261 cases without one do not get worse.

## Files

- `mosfet_plots.py`: draws the four data and forecast figures from the
  converted tables, the cases and the saved forecasts.
- `step_hold_check.py`: the count above; writes `step_hold_check.json` and
  `step_hold_real_vs_generators.png` (about 20 s on CPU).
- `mosfet_steady_logs.png`, `mosfet_switching_waveforms.png`: six random
  tables of each kind, each sensor scaled to its own range.
- `mosfet_basin_worst_waveforms.png`, `mosfet_basin_worst_logs.png`: the 12
  cases of each kind where Basin's MASE is furthest above Timestral's.
  Solid: history; dotted: truth; orange: Basin's median and 10%-90% band;
  blue: Timestral's median.

Limits: the generator windows are the last 512 points of the target only.
Covariates and longer tables are not counted, and the 16-point plateau and
10% flatness thresholds are choices. The edge grouping in the second table
uses a looser test (a jump of 30% of the history's range) than the strict
check.
