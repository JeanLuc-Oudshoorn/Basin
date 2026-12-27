# Validation leaderboard with ALFA in Group B (`val_add_v5`)

2026-12-22. This is the leaderboard of `docs/model_training/BASIN_215M_PLAN.md`, recomputed on `val_add_v5`: the same
3,058 cases and 14 sources as `val_add_v4`, plus 933 cases of ALFA in Group B. It is kept apart from the plan for now.

ALFA is a public dataset of 44 fixed-wing drone flights in which the engine or a control surface fails (Carnegie Mellon
University, CC BY 4.0).

## Main results

- **The overall order of the 14 models does not change.** Basin-Tiny stays first (0.5558), before Chronos-3-small
  (0.5728) and Timestral-209M (0.5754).
- **Group B follows the NASA ranking more closely with ALFA.** Over the 11 published models, Spearman rises from 0.800
  to 0.864 and Kendall's tau from 0.673 to 0.782.
- **ALFA is a hard source.** The best model, Timestral-209M, has 13 % less error than repeating the last value. Basin-Tiny
  is sixth on it (0.8963).
- Overall scores are higher than on `val_add_v4` because ALFA is harder than most sources. Do not compare a `val_add_v5`
  score with a `val_add_v4` score.

## Leaderboard

Lower is better; 1.0 is repeating the last value. Bold is the best in a column.

| Rank | Model | Parameters | Class | nMASE, all 15 | nMASE, weighted | Group A (8) | Group B (7) | nCRPS, all 15 |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | Basin-Tiny | 29.6M | Tiny | **0.5558** | **0.6453** | **0.3688** | 0.8884 | 0.5014 |
| 2 | Chronos-3-small | 156.0M | Medium | 0.5728 | 0.6545 | 0.3968 | 0.8712 | 0.5198 |
| 3 | Timestral-209M | 209.0M | Medium | 0.5754 | 0.6583 | 0.3974 | 0.8784 | **0.4954** |
| 4 | Simons-297M | 297M | Large | 0.5785 | 0.6661 | 0.3925 | 0.9012 | 0.5018 |
| 5 | Simons-178M | 178.0M | Medium | 0.5799 | 0.6665 | 0.3956 | 0.8979 | 0.5032 |
| 6 | Chronos-3-base | 473M | Large | 0.5848 | 0.6637 | 0.4128 | **0.8707** | 0.5327 |
| 7 | Simons-25M | 25.1M | Tiny | 0.5880 | 0.6732 | 0.4053 | 0.8996 | 0.5099 |
| 8 | TimeH2O-v1 | 108.8M | Medium | 0.5921 | 0.6770 | 0.4096 | 0.9021 | 0.5131 |
| 9 | Timestral-28M | 28.0M | Tiny | 0.5943 | 0.6730 | 0.4221 | 0.8786 | 0.5125 |
| 10 | TSFM-1-28M | 26.9M | Tiny | 0.6073 | 0.6863 | 0.4339 | 0.8919 | 0.5359 |
| 11 | TSFM-1-224M | 224.0M | Medium | 0.6168 | 0.6953 | 0.4439 | 0.8985 | 0.5422 |
| 12 | Chronos-3 tiny | 25.0M | Tiny | 0.6291 | 0.7027 | 0.4641 | 0.8907 | 0.5638 |
| 13 | Holt-Winters | – | Classical | 0.7973 | 0.8735 | 0.6201 | 1.0625 | 0.7243 |
| 14 | AutoTheta | – | Classical | 0.9123 | 0.9658 | 0.7800 | 1.0912 | 0.8452 |

- **nMASE** is the size of the forecast error, divided by that of repeating the last value. **nCRPS** is the same for the
  whole forecast range (the quantiles).
- Each source counts once in a group score (geometric mean over sources). In the weighted score a Group B source counts
  double.
- Group A is cyber-physical sensor measurements and Group B is targeted stress patterns.

## Group B per source (nMASE)

| Model | Group B (7) | kios_m300 | kios_m300_vo | cmu_vtol | cmu_m100 | surge_transistors | gan_dpt_s50 | **alfa** | alfa nCRPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronos-3-base | **0.8707** | **0.9740** | 0.8023 | **0.7477** | 0.9553 | 0.8375 | 0.9286 | 0.8740 | 0.7306 |
| Chronos-3-small | 0.8712 | 0.9740 | **0.7999** | 0.7487 | **0.9504** | 0.8455 | 0.9204 | 0.8826 | 0.7353 |
| Timestral-209M | 0.8784 | 0.9765 | 0.8869 | 0.7801 | 0.9892 | **0.8145** | **0.8559** | **0.8663** | **0.7277** |
| Timestral-28M | 0.8786 | 0.9783 | 0.8815 | 0.7878 | 0.9606 | 0.8200 | 0.8575 | 0.8808 | 0.7388 |
| Basin-Tiny | 0.8884 | 0.9829 | 0.8698 | 0.8023 | 1.0049 | 0.8156 | 0.8667 | 0.8963 | 0.7521 |
| Chronos-3 tiny | 0.8907 | 0.9772 | 0.8724 | 0.7686 | 0.9826 | 0.8419 | 0.9279 | 0.8845 | 0.7450 |
| TSFM-1-28M | 0.8919 | 0.9847 | 0.8849 | 0.7848 | 0.9932 | 0.8262 | 0.8724 | 0.9172 | 0.7842 |
| Simons-178M | 0.8979 | 0.9770 | 0.8734 | 0.7613 | 0.9959 | 0.8665 | 0.9228 | 0.9095 | 0.7653 |
| TSFM-1-224M | 0.8985 | 0.9853 | 0.9109 | 0.8023 | 1.0047 | 0.8203 | 0.8836 | 0.9012 | 0.7688 |
| Simons-25M | 0.8996 | 0.9834 | 0.8407 | 0.7852 | 0.9869 | 0.8781 | 0.9391 | 0.9023 | 0.7625 |
| Simons-297M | 0.9012 | 0.9789 | 0.8684 | 0.7807 | 1.0004 | 0.8576 | 0.9366 | 0.9054 | 0.7611 |
| TimeH2O-v1 | 0.9021 | 0.9809 | 0.8343 | 0.8079 | 1.0145 | 0.8260 | 0.9647 | 0.9095 | 0.7658 |
| Holt-Winters | 1.0625 | 1.0162 | 0.9322 | 0.9088 | 1.0806 | 0.9963 | 1.4104 | 1.1695 | 0.9762 |
| AutoTheta | 1.0912 | 1.0091 | 1.1473 | 1.0673 | 1.2006 | 1.0656 | 1.0359 | 1.1245 | 1.0168 |

## What changed from `val_add_v4`

Rank in brackets. Group A is unchanged.

| Model | All 14, v4 | All 15, v5 | Group B (6), v4 | Group B (7), v5 | Weighted, v4 | Weighted, v5 | nCRPS, v4 | nCRPS, v5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Basin-Tiny | 0.5372 (1) | 0.5558 (1) | 0.8871 (5) | 0.8884 (5) | 0.6244 | 0.6453 | 0.4871 | 0.5014 |
| Chronos-3-small | 0.5553 (2) | 0.5728 (2) | 0.8693 (1) | 0.8712 (2) | 0.6352 | 0.6545 | 0.5071 | 0.5198 |
| Timestral-209M | 0.5588 (3) | 0.5754 (3) | 0.8805 (4) | 0.8784 (3) | 0.6405 | 0.6583 | 0.4820 | 0.4954 |
| Simons-297M | 0.5603 (4) | 0.5785 (4) | 0.9005 (11) | 0.9012 (11) | 0.6460 | 0.6661 | 0.4871 | 0.5018 |
| Simons-178M | 0.5616 (5) | 0.5799 (5) | 0.8960 (8) | 0.8979 (8) | 0.6461 | 0.6665 | 0.4884 | 0.5032 |
| Chronos-3-base | 0.5682 (6) | 0.5848 (6) | 0.8701 (2) | 0.8707 (1) | 0.6457 | 0.6637 | 0.5209 | 0.5327 |
| Simons-25M | 0.5703 (7) | 0.5880 (7) | 0.8991 (10) | 0.8996 (10) | 0.6537 | 0.6732 | 0.4955 | 0.5099 |
| TimeH2O-v1 | 0.5742 (8) | 0.5921 (8) | 0.9009 (12) | 0.9021 (12) | 0.6573 | 0.6770 | 0.4987 | 0.5131 |
| Timestral-28M | 0.5778 (9) | 0.5943 (9) | 0.8783 (3) | 0.8786 (4) | 0.6551 | 0.6730 | 0.4993 | 0.5125 |
| TSFM-1-28M | 0.5897 (10) | 0.6073 (10) | 0.8878 (6) | 0.8919 (7) | 0.6667 | 0.6863 | 0.5215 | 0.5359 |
| TSFM-1-224M | 0.6004 (11) | 0.6168 (11) | 0.8980 (9) | 0.8985 (9) | 0.6774 | 0.6953 | 0.5288 | 0.5422 |
| Chronos-3 tiny | 0.6140 (12) | 0.6291 (12) | 0.8918 (7) | 0.8907 (6) | 0.6868 | 0.7027 | 0.5527 | 0.5638 |
| Holt-Winters | 0.7757 (13) | 0.7973 (13) | 1.0457 (13) | 1.0625 (13) | 0.8484 | 0.8735 | 0.7090 | 0.7243 |
| AutoTheta | 0.8988 (14) | 0.9123 (14) | 1.0857 (14) | 1.0912 (14) | 0.9512 | 0.9658 | 0.8342 | 0.8452 |

## How well the validation set predicts NASA

Both numbers compare the model order on the validation set with the order on the NASA benchmark; 1.0 is the same order.
Spearman's rho compares the ranks. Kendall's tau compares the models two by two: 0.782 means that 89 % of the pairs are
in the same order. The classical models are left out, because their large gap to the rest would raise every correlation.

| Validation score | rho, v4 | rho, v5 | tau, v4 | tau, v5 |
|---|---:|---:|---:|---:|
| **11 published models** | | | | |
| Group B | 0.800 | **0.864** (+0.064) | 0.673 | **0.782** (+0.109) |
| Weighted, all sources | 0.527 | 0.591 (+0.064) | 0.345 | 0.382 (+0.036) |
| All sources, equal weight | 0.373 | 0.373 (0) | 0.236 | 0.236 (0) |
| **12 models, with Basin-Tiny** | | | | |
| Group B | 0.832 | **0.888** (+0.056) | 0.697 | **0.788** (+0.091) |
| Weighted, all sources | 0.594 | 0.643 (+0.049) | 0.364 | 0.394 (+0.030) |
| All sources, equal weight | 0.462 | 0.462 (0) | 0.273 | 0.273 (0) |

**Reading it:** use Group B to predict the NASA order. The equal-weight score does not improve, because its order of
models stays the same.

Group B against the operational sensor benchmark also rises, but stays weak: rho 0.373 to 0.427 and tau 0.236 to 0.273
(11 models).

**How sure is the gain?** The number of models is small, so one pair changing places moves tau by 0.036. When the ALFA
recordings are redrawn at random, Group B with ALFA beats Group B without it in 85 % of the draws for rho and 69 % for
tau. ALFA was one of six datasets tried, and it was then checked on new cases, which are the ones used here. The gain is
likely, not proven.

## Where the data is

- The cases: `data/05_benchmarks/val_add_v5/cases.parquet`. ALFA is every row with `dataset == "alfa"`, the last 933 rows.
- Group, weight and number of cases per source: `data/05_benchmarks/val_add_v5/sources.json`.
- The full recordings, one file per flight: `D:/Basin/claude_scratch/val_new/alfa/tables`.
- Never train on `alfa`.

## How it was computed

- The scores of the 14 older sources are those of `val_add_v4`; their cases are unchanged. The aggregates recomputed from
  them match the plan's table.
- Every model forecast the 933 ALFA cases, and no model gave a missing value. ALFA forecasts are in
  `results/basin_next/groupb_candidates_v2` and `results/basin_next/nasa_latency` (`groupbcand2_*` and `val5alfa_*`).
- The Basin-215M checkpoints have not been run on ALFA, so they are not in the table.
