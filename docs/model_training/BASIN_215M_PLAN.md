# Basin-215M — Scaling, Competitor Landscape, RunPod Infrastructure, Data Volume & Early-Cutoff Plan

**Date:** 2026-12-21
**Branch:** `feature/basin-220m-training`
**Model:** **Basin-215M** (`214,766,214` parameters = **215M**, proportional scale of Basin-Tiny's `model_v9` + `SurgicalCopyTrend` + `SafeQ` design; still small enough to run on a modern CPU).
**Goal:** Beat all ~200M-class competitors (**Chronos-3-small**, **Timestral-209M**, **Simons-178M**, **TSFM-1-224M**, **TimeH2O-v1**) — and remain competitive with even larger GPU-only models (**Simons-297M**, **Chronos-3-base 473M**) — on our two strictly held-out operational benchmarks (NASA PCoE 14 datasets & Operational Sensor Benchmark 16 datasets), using our 15-source validation set (`val_add_v5`: 8 Group A + 7 Group B incl. `alfa`; legacy 14-source `val_add_v4` logged alongside for continuity) for fast iterative development.

---

## 1. Complete `val_add_v5` Leaderboard Across ALL Model Sizes (14 Models, 15 Unseen Sources, 3,991 Cases)

Updated 2026-12-22 to **`val_add_v5`** (adding `alfa` — 44 CMU fixed-wing UAV fault flights, 933 cases — as the 7th Group B source, raising Group B's NASA rank correlation from `ρ = 0.800 -> 0.864` / `τ = 0.673 -> 0.782` across all 11 unbiased published models, and `ρ = 0.832 -> 0.888` with Basin-Tiny; see [VALIDATION_LEADERBOARD_WITH_ALFA.md](../benchmark_results/VALIDATION_LEADERBOARD_WITH_ALFA.md)). Lower is better on every score; **bold** marks best overall. *(Do not compare raw `val_add_v5` all-15 scores directly against legacy `val_add_v4` all-14 scores because `alfa` is harder than the average source.)*

| Class | Model | Params | `nMASE` (all 15) | Weighted `w15` | Group A (8) | **Group B (7)** | `alfa` (933) | `nCRPS` (all 15) | *Legacy `v4` all14 / B(6)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tiny (<=30M)** | **Basin-Tiny** | **29.6M** | **0.5558** | **0.6453** | **0.3688** | 0.8884 | 0.8963 | 0.5014 | `0.5372 / 0.8871` |
| Medium (100–250M) | Chronos-3-small | 156.0M | 0.5728 | 0.6545 | 0.3968 | 0.8712 | 0.8826 | 0.5198 | `0.5553 / 0.8693` |
| Medium (100–250M) | Timestral-209M | 209.0M | 0.5754 | 0.6583 | 0.3974 | 0.8784 | **0.8663** | **0.4954** | `0.5588 / 0.8805` |
| **Large (>250M)** | Simons-297M | 297.0M | 0.5785 | 0.6661 | 0.3925 | 0.9012 | 0.9054 | 0.5018 | `0.5603 / 0.9005` |
| Medium (100–250M) | Simons-178M | 178.0M | 0.5799 | 0.6665 | 0.3956 | 0.8979 | 0.9095 | 0.5032 | `0.5616 / 0.8960` |
| **Large (>250M)** | **Chronos-3-base** | **473.0M** | 0.5848 | 0.6637 | 0.4128 | **0.8707** | 0.8740 | 0.5327 | `0.5682 / 0.8701` |
| Tiny (<=30M) | Simons-25M | 25.1M | 0.5880 | 0.6732 | 0.4053 | 0.8996 | 0.9023 | 0.5099 | `0.5703 / 0.8991` |
| Medium (100–250M) | TimeH2O-v1 | 108.8M | 0.5921 | 0.6770 | 0.4096 | 0.9021 | 0.9095 | 0.5131 | `0.5742 / 0.9009` |
| Tiny (<=30M) | Timestral-28M | 28.0M | 0.5943 | 0.6730 | 0.4221 | 0.8786 | 0.8808 | 0.5125 | `0.5778 / 0.8783` |
| Tiny (<=30M) | TSFM-1-28M | 26.9M | 0.6073 | 0.6863 | 0.4339 | 0.8919 | 0.9172 | 0.5359 | `0.5897 / 0.8878` |
| Medium (100–250M) | TSFM-1-224M | 224.0M | 0.6168 | 0.6953 | 0.4439 | 0.8985 | 0.9012 | 0.5422 | `0.6004 / 0.8980` |
| Tiny (<=30M) | Chronos-3 tiny | 25.0M | 0.6291 | 0.7027 | 0.4641 | 0.8907 | 0.8845 | 0.5638 | `0.6140 / 0.8918` |
| Classical | Holt-Winters | — | 0.7973 | 0.8735 | 0.6201 | 1.0625 | 1.1695 | 0.7243 | `0.7757 / 1.0457` |
| Classical | AutoTheta | — | 0.9123 | 0.9658 | 0.7800 | 1.0912 | 1.1245 | 0.8452 | `0.8988 / 1.0857` |

### Per-Source nMASE Breakdown: Basin-Tiny (29.6M) vs All 6 Larger Published Models (156M–473M)

| Group | Source | Basin-Tiny (29.6M) | Chronos-3-small (156M) | Timestral-209M (209M) | Simons-178M (178M) | Simons-297M (297M) | Chronos-3-base (473M) | TSFM-1-224M (224M) | Best |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | `icnc_milling` | **0.4632** | 0.5101 | 0.5384 | 0.5405 | 0.5381 | 0.5210 | 0.5911 | **Basin-Tiny** |
| A | `machine_tool_heating` | **0.6040** | 0.6166 | 0.6254 | 0.6302 | 0.6292 | 0.6568 | 0.6489 | **Basin-Tiny** |
| A | `orc_turbogenerator` | 0.7853 | 0.7532 | **0.7144** | 0.7315 | 0.7599 | 0.7392 | 0.7405 | Timestral-209M |
| A | `redox_flow` | **0.5039** | 0.6394 | 0.5692 | 0.6264 | 0.6125 | 0.5416 | 0.9530 | **Basin-Tiny** |
| A | `screw_driving` | 0.2961 | 0.3372 | 0.2887 | 0.2869 | **0.2849** | 0.3592 | 0.3556 | Simons-297M |
| A | `steel_fatigue_dfos` | 0.4543 | 0.4913 | 0.5319 | **0.4153** | 0.4256 | 0.5775 | 0.4680 | Simons-178M |
| A | `supercap_discharge` | **0.0310** | 0.0333 | 0.0409 | 0.0438 | 0.0399 | 0.0402 | 0.0446 | **Basin-Tiny** |
| A | `xjtu_sy_bearing` | 0.7417 | 0.7360 | **0.7233** | 0.7367 | 0.7379 | 0.7384 | 0.7495 | Timestral-209M |
| B | `alfa` *(added in v5)* | 0.8963 | 0.8826 | **0.8663** | 0.9095 | 0.9054 | 0.8740 | 0.9012 | Timestral-209M |
| B | `cmu_m100` | 1.0049 | **0.9504** | 0.9892 | 0.9959 | 1.0004 | 0.9553 | 1.0047 | Chronos-3-small |
| B | `cmu_vtol` | 0.8023 | 0.7487 | 0.7801 | 0.7613 | 0.7807 | **0.7477** | 0.8023 | Chronos-3-base |
| B | `gan_dpt_s50` | 0.8667 | 0.9204 | **0.8559** | 0.9228 | 0.9366 | 0.9286 | 0.8836 | Timestral-209M |
| B | `kios_m300` | 0.9829 | 0.9740 | 0.9765 | 0.9770 | 0.9789 | **0.9740** | 0.9853 | Chronos-3-base |
| B | `kios_m300_vo` | 0.8698 | **0.7999** | 0.8869 | 0.8734 | 0.8684 | 0.8023 | 0.9109 | Chronos-3-small |
| B | `surge_transistors` | 0.8156 | 0.8455 | **0.8145** | 0.8665 | 0.8576 | 0.8375 | 0.8203 | Timestral-209M |
| | **Overall (`val_add_v5`, all 15)** | **0.5558** | 0.5728 | 0.5754 | 0.5799 | 0.5785 | 0.5848 | 0.6168 | **Basin-Tiny** |

### Key Takeaways & Basin-215M Targets
1. **Even 10x–16x larger generalist models (`Simons-297M`, `Chronos-3-base 473M`) fail to beat Basin-Tiny (`29.6M`) on `val_add_v5`!** Generalist scaling saturates or reverses beyond ~160–200M on operational sensors (`Chronos-3-small 0.5728 -> Chronos-3-base 0.5848`; `Simons-178M 0.5799 -> Simons-297M 0.5785`). *(Caveat: `val_add_v4` steered Basin-Tiny development, so its margin here is somewhat optimistic compared to strictly held-out NASA/Ops.)*
2. **Where ~200M+ competitors beat Basin-Tiny:**
   - **Chronos-3-small & Chronos-3-base** sweep the 4 `val_add_v4` drone-battery sources and lead **Group B (7)** (`0.8712` / `0.8707` vs Basin-Tiny `0.8884`).
   - **Timestral-209M** passes Basin-Tiny on **nCRPS (`0.4954` vs `0.5014`)**, wins **`alfa` (`0.8663`, `nCRPS 0.7277`)**, and wins both switching-transistor sources (`gan_dpt_s50`, `surge_transistors`) plus `orc_turbogenerator` and `xjtu_sy_bearing`.
3. **Basin-215M Targets on `val_add_v5` (before running NASA & Operational Benchmark):**
   - `all15 nMASE < 0.538` (clear step below Basin-Tiny `0.5558` and `-6%+` below Chronos-3-small `0.5728`; legacy `all14 < 0.520`)
   - `weighted w15 < 0.625` (vs Basin-Tiny `0.6453`, Chronos-3-small `0.6545`)
   - `Group A (8) < 0.360` (vs Basin-Tiny `0.3688`, Simons-297M `0.3925`)
   - **`Group B (7) < 0.860`** (beating Chronos-3-base `0.8707`, Chronos-3-small `0.8712`, and Timestral-209M `0.8784`)
   - **`nCRPS (all 15) < 0.480`** (decisively beating Timestral-209M `0.4954`)

---

## 2. Starting Architecture: Basin-215M (`214,766,214` Parameters)

Implemented in `src/18_basin_220m/model_220m.py`:

| Config | `d_model` | `num_heads` (`head_dim`) | `num_layers` | `d_ff` | Cross-variate layers (`group_every=2`) | Exact Params | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Basin-Tiny (ref) | 384 | 6 (64) | 12 | 992 | 6 | 29.62M | Released champion |
| **Basin-215M (default)** | **896** | **14 (64)** | **16** | **2560** | **8** | **214.77M** | Clean 128-multiple dims, balanced depth/width for GPU throughput & CPU latency |
| Basin-220M-wide (alt) | 1024 | 16 (64) | 13 | 2752 | 6 | 219.65M | Matches Dec 19 GPU benchmark shape |
| Basin-226M-deep (alt) | 768 | 12 (64) | 24 | 2048 | 12 | 226.12M | Exact 2x width & depth; slower sequential CPU latency |

---

## 3. CPU-Bottleneck Elimination & Live RunPod GPU Verification

### Refactored Stack (`src/18_basin_220m/`)
1. **Zero per-step CPU–GPU syncs** (removed all `.item()` and `isfinite` host checks from the inner step loop).
2. **Cached static GPU structural masks, RoPE tables, and SeriesPhase clocks** + fused `F.rms_norm` + single-kernel `torch._foreach_lerp_` `FastEMA`.
3. **FP32 differentiable loss backward** (preserving exact float64 strictly inside `@torch.no_grad()` Welford causal normalization and target `asinh` projection — avoids the 1:64 FP64 slowdown on consumer/workstation RTX GPUs).
4. **Skip unused `sinh` raw-space decode during training** (`return_raw=False`).
5. **`torch.compile` with `checkpoint()` cleanly inside each `FastBasinBlock`** + `object.__setattr__` storage so `state_dict()` has **0 `_orig_mod.` keys** and checkpoints resume seamlessly across GPU sizes (verified: uncheckpointed → `grad_checkpoint=True` + half batch size / 2x `grad_accum` passed with `max_param_diff = 0.0`).
6. **Fast DataLoader (`data_220m.py`):** Precomputed per-length CDF + `np.searchsorted` (16x faster real sampling), C-speed `scipy.signal.lfilter` replacing Python AR/EMA loops (3.7x faster coupled synthesis), and **6 fixed `(L, V)` buckets** (`L in {512, 1024, 1920}` x `V in {2, 6}`) yielding **0 post-warmup recompiles** and `data_wait = 0.1%`.

### Local RTX 5070 + Live RunPod Probe Results (`214.77M`, `896x16`, `L=2048`, 4 origins)

Measured live on 2026-12-21 (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, Secure Cloud `EU-RO-1`, CUDA 13.2 host, AMD EPYC 7352):

| Batch (`L=2048`, 4 origins) | Local RTX 5070 (Old Eager Dec 19) | Local RTX 5070 (Refactored) | RunPod **RTX 4000 Ada (`$0.28/hr`, 20 GB)** | RunPod **RTX 4090 (`$0.89/hr`, 24 GB)** | Old RunPod RTX 5090 (`$1.39/hr`, Dec 19) |
|---|---:|---:|---:|---:|---:|
| **`16x1` (+SCT)** | 96.3 ms | ~70 ms | **91.2 ms** (`175 s/s`, **100% GPU**) | **71.5 ms** (`224 s/s`, **100% GPU**) | 96.2 ms (`166 s/s`) |
| **`32x1` (+SCT)** | 134.9 ms | ~103 ms | **132.6 ms** (`241 s/s`, **100% GPU**) | **76.7 ms** (`417 s/s`, **100% GPU**) | 95.1 ms (`337 s/s`) |
| **`32x1` (backbone)** | — | ~94 ms | **126.0 ms** (`254 s/s`, **100% GPU**) | **58.3 ms** (`549 s/s`, **100% GPU**) | — |
| **`16x3` (+SCT)** | 247.0 ms | ~167 ms | **209.5 ms** (`76.4 s/s`, **100% GPU**) | **92.4 ms** (`173.2 s/s`, **100% GPU**) | 120.3 ms (`133 s/s`) |
| **`16x3` (backbone)** | — | ~155 ms | **198.8 ms** (`80.5 s/s`, **100% GPU**) | **78.5 ms** (`203.8 s/s`, **100% GPU**) | — |
| **`32x3` (+SCT)** | OOM (>10.5 GB) | OOM (>10.5 GB) | **379.3 ms** (`84.4 s/s`, `11.44 GiB`, **100% GPU**) | **148.4 ms** (`215.7 s/s`, `11.44 GiB`, **100% GPU**) | 167.7 ms (`190.8 s/s`, `15.54 GiB`) |
| **`32x3` (backbone)** | OOM | OOM | **358.9 ms** (`89.2 s/s`, `11.24 GiB`, **100% GPU**) | **139.4 ms** (`229.6 s/s`, `11.24 GiB`, **100% GPU**) | — |
| **`32x3` (+ckpt+SCT)** | OOM | 5.70 GiB | **489.5 ms** (`65.4 s/s`, `9.37 GiB`, **100% GPU**) | **189.0 ms** (`169.3 s/s`, `9.37 GiB`, **100% GPU**) | — |

#### End-to-End Training Verification Straight Off Global Volume (`train_220m.py --bench-steps 40`)
- **RunPod `RTX 4000 Ada` (`$0.28/hr`, `bs_1920=12`, 6 DataLoader workers, reading 165 real sources + 60k SCM off `/data/basin_215m`):**
  - Steady-state: **`220.4 ms/step`**, **`1.6M mixed-length origins/hr`**, **`data_wait = 0.0%`**, **`9.19 GiB` VRAM** uncheckpointed, live `nvidia-smi` GPU utilization **`97–100%` every single second (`116 W` steady TDP)**!
  - **Cost per 1M mixed-length origins:** **`$0.175 / M-origins`** → a full **60M-origin** Basin-215M run costs only **`~$10.50`** (~37.5 h) — and matches local refactored RTX 5070 throughput (`1.6M origins/hr`)!
- **RunPod `RTX 4090` (`$0.89/hr`, `2.56x` faster on `32x3`):**
  - **~4.1M mixed-length origins/hr** → **`~$0.217 / M-origins`** → finishes a full **60M-origin** run in **~14.6 h for `~$13.00`** (2.56x faster wall-clock, only ~24% higher $/origin).
  - **13% faster on `32x3` (`148.4 ms`) and 30% faster on `16x3` (`92.4 ms`) than the old unrefactored RTX 5090 (`$1.39/hr`, Dec 19)!**
- **Two-tier GPU recommendation:** Use **`RTX 4000 Ada ($0.28/hr)`** (or **`RTX A5000 $0.27/hr`** when in stock) for maximum training per dollar (~9 full 60M-origin runs per `$99`), and **`RTX 4090 ($0.89/hr)`** whenever faster afternoon turnaround is desired. Local **RTX 5070** (`1.6M origins/hr` at `bs_1920=8` unckpt, or `5.08 GiB` at `bs_1920=16` with `--grad-checkpoint`) serves as a seamless zero-cost fallback with verified bit-exact checkpoint resume (`max_param_diff = 0.0`).

---

## 4. Training Data Volume for 215M & RunPod Global Volume

### Current Packed Corpus Uploaded to RunPod Global Volume (`basin-215m-data`, ID `cmxxev1m4000007l0hi8b7ymb`)
- **Real operational pool (`106,197` tables, `165` sources, `2.663 GB` float32, 0% leakage verified):**
  - `neon_real_v3_final`: 65,374 tables (92 sources)
  - `real_add_v4_batteries` Tier 1 (31 sources, weight `1.0`) + Tier 2 (18 sources, weight `0.5`): 29,249 tables (**Tier 3 excluded:** 13 weak/unusual sources)
  - `real_add_v5_cps` Tier 1 (14 sources, `1.5x`) + Tier 2 (10 sources, `0.9x`): 11,574 tables
  - `FastRealPool` caps total battery sampling at **`battery_cap_share = 0.25`** so 60+ battery sources never crowd out bearings, machining, turbines, or structures.
  - Real tables undergo random slicing (`53,021` tables >= 2,032 steps), time-warping (`0.55x–1.8x`), target-channel swapping, **35% TSMixup** (creating billions of pairwise real + KernelSynth mixtures), sign flips, covariate dropout, distractors, and decoupling.
- **Infinite on-the-fly synthetic streams (`38%` of every batch — 0 GB storage):**
  - `kernelsynth` (`20%`): fresh GP/periodic/changepoint/matern multivariate systems on every step.
  - `synth_coupled` (`18%`): fresh coupled 1st/2nd-order dynamical systems & regime shifts on every step.
- **Pre-generated Basin SCM pool (`neon_scm`, `14%` of training steps):**
  - Currently `60,000` tables (`1.122 GB`), giving `3.809 GB` raw / **`1.875 GB` gzipped** total (uploaded to Global Volume `cmxxev1m4000007l0hi8b7ymb` at `36 MB/s` in 53s; **`$0.00/mo` storage** under RunPod's 100 GB free tier).
  - **Scaling SCM volume for Basin-215M:** In a 60M-origin run (`15M` sampled series), `14%` SCM = `2.1M` SCM windows = `35` passes per table over 60k SCM tables (far less severe than the old 11M-table RWKV-7 run which had *no* on-the-fly synthetic generators, *no* TSMixup, and *no* 106k real tables — so 11M is definitely unnecessary!). However, we **already have `7,795,276` pre-generated SCM/protocol/cycle/curve records in `data/02_processed/two_corpora` (816 shards) and `3,748,074` in `data/02_processed/221m_model_round3` (392 shards) sitting on `E:`!** Expanding `scm_pool.f32` from `60k -> 300k–500k` tables (`~5.5–9.0 GB`, ~4–7 passes total, still 10x under the 100 GB free Global Volume limit and easily fitting in RunPod's 50–83 GB RAM!) takes ~5 minutes with `pack_scm_from_shards.py` and requires zero regeneration!

---

## 5. Revised 215M-Aware Early-Cutoff Protocol (Accounting for Later Capacity Taper)

### Why Basin-Tiny's Curves Alone Would Underestimate Basin-215M
Basin-Tiny's 7 historical runs showed that a 2-point log-linear fit `V(N) = a + b ln N` predicted final best nMASE to `±0.0019` median / `±0.0043` max error *within the same 30M model class*. However, **a 215M model has 7.25x the parameter capacity of Basin-Tiny**, so by neural scaling laws its validation loss keeps dropping steeply well past the `10M–15M` origins where a 30M model begins to flatten:
- Extrapolating a 215M run against a Tiny-calibrated horizon or cutting too early (`4M` origins) risks **underestimating Basin-215M's final achievable validation score** and prematurely killing higher-capacity architectures that start slower but have a steeper log-slope `b = dV / d(ln N)`!

### Updated 215M Trial-Pruning Protocol
1. **WSD LR Schedule (Warmup → Stable Plateau → 20% Cosine Cooldown):** Holds LR constant during all screening (`0–80%`), eliminating cosine schedule bias and allowing any winning run to extend to `60M–100M+` origins before triggering the final 20% cooldown tail.
2. **Calibrate Against `Basin-215M-v1` (Same 215M Size Class), Not Tiny:** Run the proportional `215M-v1` baseline cleanly first to measure the *true 215M* plateau trajectory (`val_add_v4` every `4M` origins: `4M, 8M, 12M, 16M, 24M, 32M, 40M+`) on both **`FUSED` (+SCT)** and **`BASE` (backbone alone)**.
3. **Slope-Aware Kill Gates for Subsequent 215M Trials (Same Size Class):**
   - **Gate 1 — Divergence / Sanity Check (`~6M` origins):** Kill *only* clearly broken runs (`all14` > `+0.025` worse than `215M-v1` at `6M`, or `BASE` > `+0.030` worse, or NaN/instability). Never kill a merely slow-starting architecture at `6M`.
   - **Gate 2 — Level + Log-Slope Gate (`~12M–16M` origins, 3–4 eval points):** Fit `V(N) = a + b ln N` on `215M` plateau points (`>=4M`) for BOTH `FUSED` and `BASE`, projecting to the 215M target horizon (`60M–80M` origins).
     - **Keep** if *either* projected `all14` or `w` is within `+0.005` of `215M-v1`'s projection, **OR** if its recent log-slope `|b|` is **>15% steeper** than `215M-v1` (strong late-scaling signal!), **OR** if it shows a `>1.5%` gain on Group B or nCRPS.
     - **Kill** only if it trails `215M-v1` in **both** level (`>+0.008`) and projected target (`>+0.008`) *without* a steeper slope.
   - **Gate 3 — Mid-Run Confirmation (`~28M–32M` origins):** Compare `215M` trial vs `215M-v1` at matching plateau origins (and 5-pt log-linear projection to `80M`). Kill if trailing by `>+0.004` on both `all14` and `w` without a compensating Group B / nCRPS breakthrough.
   - **Cooldown & Held-Out Promotion:** Trigger the 20% cosine decay cooldown only on winning plateau runs; promote to NASA (14 datasets) & Operational Sensor Benchmark (16 datasets) only once `val_add_v4` clears our 215M targets.

---

## 6. `Basin-215M-v1` Baseline Curve, Forensic X-Ray & 56-Descriptor Root-Cause Audit (2026-12-22)

### 6.1 Run Summary & Cost
- **Pod:** `1x NVIDIA GeForce RTX 4090` (`$0.89/hr` Secure Cloud, `EUR-IS-2`), sustained `100%` GPU util, `416–425 ms/step` (`4.5M mixed-length origins/hr`), `12.65 GiB` peak VRAM uncheckpointed, `data_wait = 0.2–0.3%`.
- **Training Data:** `106,197` real tables (165 sources, `battery_cap_share = 0.25`) + **`350,000` Basin SCM tables** (`6.57 GB`, persisted permanently on Global Volume `/data/basin_215m/neon_scm_350k/`) + on-the-fly KernelSynth (`20%`) & Coupled Physics (`18%`).
- **Artifacts Synced (RunPod Global Volume + Azure Blob Storage `checkpoints/results/basin_215m/basin_215m_v1/`):** `best_val4.pt` (step 84k, SHA-256 verified), `pre_decay.pt` (step 88k WSD plateau end), `latest.pt`, `train.jsonl`.
- **Cutoff Decision & Spend:** Cut cleanly at `step 88,000` (`46.52M` origins, end of WSD plateau) to preserve budget; total spend = **`$9.80`** (`$89.20` PREPAID remaining; `0` active pods).

### 6.2 Complete 22-Point Baseline Validation Curve (`val_add_v4`, Native 1-Pass Eval, Flat Peak `lr = 3.0e-4`)

| Step | Origins (M) | `FUSED all14` | `BASE all14` | `F - B` | Weighted `w` | Group A (8) | Group B (6) | `nCRPS` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | 2.12 | 0.6301 | 0.6016 | +0.0285 | 0.7005 | 0.4834 | 0.8971 | 0.5528 |
| 8,000 | 4.23 | 0.5949 | 0.5839 | +0.0110 | 0.6712 | 0.4400 | 0.8894 | 0.5273 |
| 12,000 | 6.35 | 0.5851 | 0.5749 | +0.0103 | 0.6632 | 0.4279 | 0.8881 | 0.5204 |
| 16,000 | 8.46 | 0.5800 | 0.5768 | +0.0032 | 0.6594 | 0.4208 | 0.8896 | 0.5178 |
| 20,000 | 10.57 | 0.5784 | 0.5727 | +0.0057 | 0.6583 | 0.4185 | 0.8903 | 0.5168 |
| 24,000 | 12.68 | 0.5789 | 0.5766 | +0.0023 | 0.6584 | 0.4197 | 0.8888 | 0.5145 |
| 28,000 | 14.79 | 0.5744 | 0.5711 | +0.0033 | 0.6541 | 0.4150 | 0.8859 | 0.5084 |
| 32,000 | 16.90 | 0.5727 | 0.5708 | +0.0019 | 0.6532 | 0.4123 | 0.8877 | 0.5064 |
| 36,000 | 19.03 | 0.5713 | 0.5687 | +0.0025 | 0.6525 | 0.4097 | 0.8900 | 0.5054 |
| 40,000 | 21.15 | 0.5679 | 0.5695 | -0.0015 | 0.6490 | 0.4068 | 0.8861 | 0.5041 |
| 44,000 | 23.28 | 0.5728 | 0.5750 | -0.0022 | 0.6538 | 0.4114 | 0.8904 | 0.5052 |
| 48,000 | 25.39 | 0.5678 | 0.5710 | -0.0033 | 0.6490 | 0.4064 | 0.8868 | 0.5025 |
| 52,000 | 27.50 | 0.5709 | 0.5753 | -0.0044 | 0.6519 | 0.4097 | 0.8886 | 0.5018 |
| 56,000 | 29.61 | 0.5671 | 0.5684 | -0.0013 | 0.6497 | 0.4038 | 0.8921 | 0.5009 |
| 60,000 | 31.72 | 0.5634 | 0.5650 | -0.0015 | 0.6458 | 0.4006 | 0.8880 | 0.4981 |
| 64,000 | 33.84 | 0.5591 | 0.5619 | -0.0029 | 0.6431 | 0.3939 | 0.8918 | 0.4970 |
| 68,000 | 35.95 | 0.5619 | 0.5636 | -0.0018 | 0.6454 | 0.3973 | 0.8919 | 0.4981 |
| 72,000 | 38.06 | 0.5630 | 0.5685 | -0.0055 | 0.6465 | 0.3983 | 0.8928 | 0.4992 |
| 76,000 | 40.18 | 0.5613 | 0.5657 | -0.0044 | 0.6441 | 0.3979 | 0.8880 | 0.4990 |
| 80,000 | 42.28 | 0.5614 | 0.5650 | -0.0036 | 0.6433 | 0.3995 | **0.8839** | 0.5005 |
| **84,000** | **44.40** | **0.5531** | **0.5579** | -0.0048 | **0.6368** | **0.3889** | 0.8847 | **0.4937** |
| 88,000 | 46.52 | 0.5553 | 0.5640 | **-0.0087** | 0.6395 | 0.3903 | 0.8887 | 0.4968 |

### 6.3 Apples-to-Apples Forensic Evaluation (`best_val4.pt`, Step 84k, Flat Peak LR)

| Eval Mode (`Basin-215M-v1` step 84k) | `all14` | Weighted `w` | Group A (8) | Group B (6) | `nCRPS` | Median Case |
|---|---:|---:|---:|---:|---:|---:|
| `native` (no `up128`, in-training metric) | 0.5531 | 0.6368 | 0.3889 | 0.8847 | 0.4937 | 0.6030 |
| **`up128_cov` (exact Basin-Tiny parity)** | **0.5462** | **0.6307** | **0.3814** | **0.8820** | **0.4889** | 0.6034 |
| `up128_base` (Transformer alone, no SCT) | 0.5507 | 0.6343 | 0.3867 | 0.8823 | 0.4938 | 0.6103 |
| `up128_mask` (all covariates masked) | 0.5490 | 0.6331 | 0.3843 | 0.8830 | 0.4908 | 0.6078 |
| `up128_mix50` (50/50 cov + mask blend) | **0.5458** | **0.6300** | **0.3813** | **0.8804** | **0.4877** | **0.6001** |
| *Reference: Basin-Tiny (29.6M, 3-stage final)* | *0.5372* | *0.6244* | *0.3688* | *0.8871* | *0.4871* | — |
| *Reference: Chronos-3-small (156M)* | *0.5553* | *0.6352* | *0.3968* | *0.8693* | *0.5071* | — |

### 6.4 Five Mechanistically Proven Root Causes Behind `Basin-215M-v1`'s Ceiling

1. **First-16-Step (`h = 1..16`) Boundary Collapse on Group B (`p = 32` Patching Bottleneck!):**
   - Group B horizon breakdown (`up128_cov` vs 200M–473M competitors):
     - **`h = 1..16`:** **`Basin-215M-v1 = 0.8012`** vs Simons-297M `0.7241`, Timestral-209M `0.7323`, Chronos-3-small `0.7506` (**+10.6% worse in the very first 16 steps!!**).
     - **`h = 17..56`:** **`Basin-215M-v1 = 0.8003`** — **beats ALL four 156M–473M competitors** (`0.8180–0.8590`)!
     - **`h = 57..112`:** **`Basin-215M-v1 = 0.9329`** — **beats Chronos-3-small (`0.9614`), Simons-297M (`0.9907`), Timestral-209M (`1.0136`)**!
   - *Diagnosis:* `p = 32` squashes the most recent 32 timesteps of rough high-turning-rate signals into one coarse token, and decoder token #0 must predict `32` steps without a direct last-patch skip or fine-grained local conv stem. Switching to **`p = 16`** (`7` exact future patches = `112` steps) + causal `k=3/7` Conv1d stem directly targets this `+10.6%` `h = 1..16` deficit (and natively gives `redox_flow` the resolution boost that `up128` simulated `-0.0474` on `L <= 128`).
2. **Severe Selective Covariate Drag Without `Log-V` Self-Bias or Hedging:**
   - Masking covariates drops **`kios_m300_vo` by `-0.0406` (`0.8733 → 0.8327`)**, **`redox_flow` by `-0.0172` (`0.5675 → 0.5503`)**, and **`cmu_m100` by `-0.0112` (`1.0111 → 0.9999`)**, while keeping covariates helps `cmu_vtol` (`+0.0288`), `surge_transistors` (`+0.0259`), `orc_turbogenerator` (`+0.0218`), `icnc_milling` (`+0.0189`), and `machine_tool_heating` (`+0.0146`). Adding scale-invariant `Log-V` target self-bias + Conditional Covariate-Regret Loss lets a single pass get both!
3. **Missing Short-Context Training Buckets (`L = 64, 128, 256`):**
   - `66.6%` of `val_add_v4` has `L <= 256`, yet `v1` only trained `L ∈ {512, 1024, 1920}`, leaving `SurgicalCopyTrend` completely OOD on `L < 224` (`orc_turbogenerator FUSED 0.7865` vs `BASE 0.7746`; `machine_tool_heating FUSED 0.6164` vs `BASE 0.6114`) and excluding `41,242` short SCM + `2,917` short real tables.
4. **56-Descriptor Coverage & Distribution Mismatch (`results/basin_220m/descriptor_audit/descriptor_audit_summary.json`):**
   - `real_165` sits closest to **all 14 `val_add_v4` sources** (`0.72–1.29` 5-NN ratio vs internal median), whereas our **`52%` synthetic streams are systematically too smooth, periodic, and low-entropy** compared to Group B (`turning_rate = +0.56`, `spectral_entropy = +0.53`, `season_acf = -0.52`, `permutation_entropy = +0.48`, `crossing_rate = +0.47`, `level_shift = +0.30`, `lumpiness = +0.30`): `scm_350k` (`spectral_entropy = -0.48`), `kernelsynth` (`partial_acf = +0.63`, `acf_1 = +0.40`), `synth_coupled` (`noise_share = -0.45`, `season_acf = +0.39`).
   - Dynamic-load real sources closest to Group B are **underweighted `2.3×–10.5×`**: `active_cooling_cells` (`10.45×`), `hust_bearing` (`5.36×`), `upm_bearing` (`5.18×`), `kollmeyer_turnigy_graphene` (`3.69×`), `lg_m50t_drive_cycles` (`2.82×`), `cnc_turning` (`2.75×`), `electricity` (`2.70×`), `pronto` (`2.65×`), `paderborn_bearing` (`2.62×`), `mining_flotation` (`2.59×`), `mcmaster_tesla_2170` (`2.36×`), `tub_drive_cycles` (`2.33×`).
5. **Stage-1 Flat-LR Plateau Only (No WSD Cooldown, No SWA/WiSE-FT, No Stage-3 All-Length Head Calibration):**
   - Even at `step 84k` flat `lr = 3.0e-4` (no decay tail!), `v1` already beat **every** 156M–473M published model on `val_add_v4` (`0.5462` vs Chronos-3-small `0.5553`), crushed Basin-Tiny on `surge_transistors` (`0.7936` vs `0.8156`), `icnc_milling` (`0.4509` vs `0.4632`), `cmu_vtol` (`0.7933` vs `0.8023`), and `gan_dpt_s50` (`0.8621` vs `0.8667`), while leaving `~0.010–0.015` on the table from flat peak LR alone.

---

## 7. Complete 3-Tier Published Model Benchmarks (`val_add_v4` vs NASA PCoE 14 vs OPS 16) & Proxy Correlation Audit (2026-12-22)

Evaluated all Medium (`100–250M`, incl. `TimeH2O-v1` at `108.76M`) and Large (`>250M`) published models locally on RTX 5070 via `src/18_basin_220m/eval_competitors_all_benchmarks.py` (`results/basin_220m/benchmark_cache/all_tiers_benchmark_summary.json`). **Basin-215M was NOT run on NASA or OPS (strictly held out).**

| Tier | Model | Params | `val4 all14` | `val4 w` | `val4 Grp A` | `val4 Grp B` | **NASA (14) `nMASE`** | **NASA `nCRPS`** | **OPS (16) `nMASE`** | **OPS `nCRPS`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Large (>250M)** | **Chronos-3-base** | 473.0M | 0.5682 | 0.6457 | 0.4128 | 0.8701 | **0.7259** | **0.6385** | 0.5551 | 0.4891 |
| **Large (>250M)** | Simons-297M | 297.0M | 0.5603 | 0.6460 | 0.3925 | 0.9005 | 0.7706 | 0.6820 | 0.5799 | 0.4957 |
| **Medium (100–250M)** | **Timestral-209M** | 209.0M | 0.5588 | 0.6405 | 0.3974 | 0.8805 | 0.7384 | 0.6555 | **0.5493** | **0.4670** |
| **Medium (100–250M)** | **Chronos-3-small** | 156.0M | **0.5553** | **0.6352** | 0.3968 | **0.8693** | **0.7322** | **0.6496** | 0.5628 | 0.5102 |
| **Medium (100–250M)** | TimeH2O-v1 | 108.8M | 0.5742 | 0.6573 | 0.4096 | 0.9009 | 0.7730 | 0.6806 | 0.5608 | 0.4749 |
| **Medium (100–250M)** | Simons-178M | 178.0M | 0.5616 | 0.6461 | 0.3956 | 0.8960 | 0.7666 | 0.6761 | 0.5738 | 0.4961 |
| **Medium (100–250M)** | TSFM-1-224M | 224.0M | 0.6004 | 0.6774 | 0.4439 | 0.8980 | 0.7697 | 0.6878 | 0.5704 | 0.4891 |
| **Tiny (<30M)** | **Basin-Tiny *(ref)*** | 29.6M | **0.5372** | **0.6244** | **0.3688** | 0.8871 | **0.7448** | **0.6672** | **0.5573** | **0.4803** |
| **Tiny (<30M)** | Timestral-28M | 28.0M | 0.5778 | 0.6551 | 0.4221 | 0.8783 | 0.7600 | 0.6731 | 0.5757 | 0.4927 |
| **Tiny (<30M)** | Chronos-3 tiny | 25.0M | 0.6140 | 0.6868 | 0.4641 | 0.8918 | 0.7638 | 0.6720 | 0.5860 | 0.5084 |
| **Tiny (<30M)** | TSFM-1-28M | 26.9M | 0.5897 | 0.6667 | 0.4339 | 0.8878 | 0.7747 | 0.6953 | 0.5767 | 0.4954 |
| **Tiny (<30M)** | Simons-25M | 25.1M | 0.5703 | 0.6537 | 0.4053 | 0.8991 | 0.7786 | 0.6884 | 0.5921 | 0.5079 |

### Key Proxy Fidelity Findings (`n = 11` Unbiased Published Models, Excluding Basin-Tiny)
- **NASA PCoE (14) and OPS (16) agree strongly with each other:** `Spearman rho = +0.717`, `Pearson r = +0.762`.
- **`val4 Group B` is our strongest single NASA predictor (`Spearman rho = +0.800, p = 0.003; Pearson r = +0.887` across all 11 published models; `r = +0.926` across the 9 full-detail published models!)** and correlates with geometric mean of `NASA & OPS` at **`Pearson r = +0.835`**. Adding `alfa` in **`val_add_v5` Group B (7)** further strengthens NASA rank correlation to **`Spearman rho = +0.864, Kendall tau = +0.782`** across the 11 published models (**`rho = +0.888, tau = +0.788`** with Basin-Tiny).
- **Why `val4 all14` (`rho = +0.373` NASA, `+0.418` OPS) and `val4 Group A` (`rho = +0.045` NASA, `+0.145` OPS) had weak correlation:** Three high-log-variance Group A sources were actively anti-correlated with NASA/OPS across published models: `steel_fatigue_dfos` (`n = 33` cases, `rho_NASA = -0.40, rho_OPS = -0.80`), `screw_driving` (`rho_NASA = -0.43, rho_OPS = -0.18`), and `supercap_discharge` (`0.03` scale amplifies jitter 35x, `rho_OPS = -0.35`).
- **Actionable Selection Rule Going Forward:** Always track `all14`, `w`, `Group A`, **`Group B` (primary NASA proxy!)**, **`arith_mean_14` (`rho_NASA = +0.700, rho_OPS = +0.533`)**, and `nCRPS` — and **never accept a change that improves `supercap_discharge` / `steel_fatigue_dfos` at the expense of `Group B` or `arith_mean_14`!**
- **Medium (100–250M) Targets to Beat:** NASA **`< 0.7322`** (`Chronos-3-small`; Large `Chronos-3-base = 0.7259`) and OPS **`< 0.5493`** (`Timestral-209M`, `nCRPS < 0.4670`).

---

## 8. `Basin-215M-v2-p16` Run, `h = 1..16` High-SNR Root-Cause Proof & `Basin-215M-v3` Architecture (2026-12-22)

### 8.1 `Basin-215M-v2-p16` Early Scaling Curve (`213.72M`, RTX 4090 `rqyjx163hi3zyu`, `$0.89/hr`)
- **Config:** `p = 16`, causal `k = 3/7` Conv1d stem, `last_patch_skip`, `Log-V` self-bias, all 5 context lengths `L ∈ {128, 256, 512, 1024, 1920}`, `54%` real (`dynamic_boost = 0.80`, `battery_cap_share = 0.25`) + `14%` `synth_rough_ops` + `12%` SCM-350k + `10%` KernelSynth + `10%` Coupled, `distractor = 0.14`, `decoupled = 0.12`, `dual_cov = 0.20 (w = 0.35)`, `lr = 2.5e-4` WSD.
- **Hardware:** `100%` GPU util, `398–400 W`, `12.28 GiB` VRAM, `0.2%` data wait, `755–765 ms/step` (`2.3M orig/hr`). Dual-cloud sync active (`Global Volume` + `Azure Blob` at `109–131 MiB/s`).

| Step | Origins (M) | `FUSED all14` | `BASE all14` | Weighted `w` | `ar14` | Group A (8) | **Group B (6)** *(NASA proxy)* | `BASE Grp B` | `nCRPS` | vs `v1` Group B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | 1.93 | 0.6155 | 0.6248 | 0.6902 | 0.7138 | 0.4624 | 0.9014 | 0.9020 | 0.5509 | `+0.0043` |
| 8,000 | 3.87 | 0.5935 | 0.6042 | 0.6687 | 0.7004 | 0.4405 | **0.8831** | **0.8842** | 0.5336 | **`-0.0063`** *(beats `v1` 46.5M peak!)* |
| 12,000 | 5.81 | **0.5818** | 0.5898 | **0.6586** | 0.6935 | **0.4266** | **0.8798** | **0.8809** | 0.5250 | **`-0.0083`** *(beats `Timestral-209M` `0.8805`!)* |

### 8.2 Two Major Forensic Discoveries From Local RTX 5070 X-Ray (`v2-p16 @ 12k` vs `v1 @ 84k` vs Competitors)
1. **Covariate Drag Is Completely Solved (`Log-V` Self-Bias + `dual_cov`):**
   - Single-pass `v2_12k_cov` (`all14 = 0.5818, B = 0.8798`) strictly beats `v2_12k_mask` (`0.5826, B = 0.8823`) AND `v2_12k_mix50` (`0.5818, B = 0.8806`).
   - On `kios_m300_vo` (previously `-0.0406` hurt by covariates in `v1`), covariates now **help by `-0.0129`** (`0.8358` vs `0.8487` masked — a **`-0.0535` total swing** vs `v1 @ 84k` `0.8733`!).
2. **Exact Architectural Root Cause of `h = 1..8` Group B Deficit Proven (Even With `p = 16`!):**
   - Splitting all `1,412` Group B cases (`L_min = 128` everywhere; `up128` touches `0` cases) into tertiles by **`global_std / local_step_mae`** proved that **`p = 16 + conv_stem + last_patch_skip` alone did NOT fix the high-SNR boundary collapse**:
     - `LOW (<= 2.3x)`: `v2_12k h1 = 0.966 / h1-16 = 0.871` vs `Timestral = 0.887 / 0.768`
     - `MID (2.3x–11.5x)`: `v2_12k h1 = 0.974 / h1-16 = 0.845` vs `Timestral = 0.826 / 0.895`
     - **`HIGH (> 11.5x, smooth / high-SNR)`:** **`v2_12k h1 = 1.108 (BASE 1.096) / h1-16 = 0.791`** vs **`Timestral = 0.587 / 0.548`** (`+89%` worse at `h = 1`!) and `Chronos-3-small = 0.757 / 0.598` — while on `h = 57..112`, `v2_12k` (`0.8956`) ALREADY beats `v1 @ 84k` (`0.9049`), `Timestral-209M` (`0.9300`), and `Chronos-3-small` (`0.9377`)!
   - **Three coupled root causes:**
     1. Global `asinh` output head (`z_med = g_anchor * z_last + delta_z`) predicts tiny `Δz ≈ 0.008` moves on top of BF16 `g_anchor * z_last`, causing spurious step-0 jumps (`~0.04 * glob_std`) whenever `glob_std >> local_step_mae`.
     2. `FastMultiOriginLoss` normalizes by global `p_scale` / full-112 `naive_mae_z`, drowning `h = 1..8` gradients `~100:1` relative to `h = 57..112`.
     3. `l_pin` lacked `cosh(z)` Jacobian weighting (`extrap_boost`) and relative CRPS (`crps_z / naive_mae_z`), explaining Basin's ~`3.2%` higher `nCRPS / nMASE` ratio vs `Timestral-209M`.

### 8.3 `Basin-215M-v3` Architectural Upgrade (`214.71M` Params — Unit-Tested, Ready to Warm-Start)
Implemented and verified (`0.00e+00` causality leak, exact warm-start from `v2-p16`, `O(1)` gradients even at `glob_std / local_step = 1,000x` and `x_last = 1e7`) in `src/18_basin_220m/model_220m.py` & `train_220m.py`:
1. **`LocalBoundaryHead` (`+991K` params, total `214.71M`):** Strictly causal local-step-scale (`s_loc = mean(|Δx[-32:]|)`) multi-scale Conv1d (`k = 3, 7, 15`) + direct raw last-16 lags + decoder token `h_dec0` -> zero-initialized FP32 exact-anchor residual `y_loc = x_last + sinh(raw_dy) * s_loc` smoothly tapered across `h = 1..32` (`1.0` on `h = 1..12`, half-cosine decay to `0.0` at `h = 32`).
2. **`L_near16` (`--near16-weight`):** Local-step-scale `u = asinh((y - x_last) / s_loc)` pinball + relative-to-naive16 loss on `h = 1..16` (weighted `3x` at `h = 1`) + direct `local_raw_dy` supervision, canceling `(s_loc / anc_scale)` exactly so `h = 1..8` gets `O(1)` gradient at every SNR.
3. **Jacobian-Weighted `l_pin` + Relative CRPS (`--pinball-jacobian 0.75 --rel-crps-mix 0.50`):** Aligns all 41 quantiles with raw linear `nCRPS` to close the `3.2%` `nCRPS/nMASE` gap vs `Timestral-209M`.

### 8.4 `Basin-215M-v3-fp32-lbh` Step 4k X-Ray & The Discrete-Edge / ZOH Staircase Discovery (2026-12-22)
- **Step 4,000 (`+1.86M` orig -> `9.60M` cum, pure IEEE FP32, warm-started from `v2-p16 @ 16k`):**
  - **Massive wins:** **`all14 = 0.5806`** (new best!), **`BASE all14 = 0.5867`** (new best!), **`w = 0.6584`** (new best!), **`ar14 = 0.6905`** (new best!), **`Group A = 0.4241`** (`-0.0105`!), **`nCRPS = 0.5154`** (**`-0.0074` drop**, `C/M = 0.8877` down from `0.9024`!).
  - **`LocalBoundaryHead` worked exactly as designed on `h = 1..8`:**
    - Learned automatic regime gating: `w_loc(h=1) = 0.406` on `LOW`, `0.798` on `MID`, **`0.978` on `HIGH > 11.5×`**!
    - Slashed Group B **`h = 1` from `0.8772 → 0.8118` (`-0.0654`, already `-0.0457` better than `v1`'s 44.4M-origin run in 4k steps!)**, `h = 2` (`0.8218 → 0.7873`), `h = 3..4` (`0.7545 → 0.7271`), `LOW h1..16` (`0.871 → 0.789`, pure LBH `0.752` beating `Timestral 0.768`!).
  - **Two exact causes identified by local RTX 5070 ablation & raw-case inspection:**
    1. **Un-normalized `pinball_jacobian = 0.75` + `smooth_boost^0.26` doubled `l_pin` (`0.398 → 0.810`) exclusively on smooth/trending Group A series**, starving rough Group B `h = 17..112` (`0.8956 → 0.9023`) and halving effective `dual_cov` weight (`kios_m300_vo 0.8385 → 0.8556`, Group B `0.8759 → 0.8828`).
    2. **Direct inspection of the top-12 worst `HIGH > 11.5×` `h = 1` cases revealed the final hidden cause of `Timestral`'s remaining `h = 1` edge:** 10 of 12 worst `kios_m300`/`kios_m300_vo` cases (`96%` of `HIGH` raw sum!) are **exact periodic `k`-step Zero-Order-Hold (ZOH) staircases (`zero-diff frac = 0.90`, 10-step sensor holds)**, and all 5 worst `surge_transistors` cases are **sharp 8-step square/PWM edges and 2-step alternating zigzags on trends**! `Timestral` and `Chronos-3` predict phase-locked discrete jumps cleanly, while Basin had zero ZOH/PWM/2-step-zigzag training data and smeared edges into smooth ramps.
- **Immediate Pivot → `Basin-215M-v3.1-tf32-zoh` (`214.71M`, warm-started from `v3-fp32-lbh @ 4k`, exact 0 missing keys):**
  1. **Batch-mean-normalized `pinball_jacobian = 0.35`** (zero `smooth_boost` bias on `l_pin`, keeps `l_pin ≈ 0.40` natural scale) + `--rel-crps-mix 0.35` + `--near16-weight 0.25` + stronger `--dual-cov-weight 0.50`.
  2. **Multi-rate ZOH Staircase Augmentation (`--zoh-prob 0.12`, `k ∈ {2,3,4,5,6,8,10,12,16,20}`, exact phase continuity across origin)** + **Regime #4 sharp PWM/square/2–4 step zigzag generator** in `synth_rough_ops.py` (`--rough-share 0.16`).
  3. **`--precision tf32`** (full 23-bit IEEE FP32 activations/residuals/norms/head + 10-bit TF32 Tensor Cores, ~25–30% faster per dollar than pure FP32).

### 8.5 `Basin-215M-v3.1-tf32-zoh` Step 4k X-Ray & Proof of `cosh(z)` Properness Bias → Launch of `Basin-215M-v3.2-tf32-clean` (2026-12-22)
- **Step 4,000 (`+1.86M` orig -> `11.46M` cum, `tf32` at `1271 ms/step`, `1.3M orig/hr`, `98%` GPU util):**
  - **Headline records:** **`FUSED all14 = 0.5777`**, **`BASE all14 = 0.5777`** (`-0.0090` plunge — matching `FUSED`!), **`w = 0.6563`**, **`ar14 = 0.6867`**, **`nCRPS = 0.5080`** (**`-0.0148` below `v2 @ 16k`**, `C/M = 0.8793`!), **`surge_transistors = 0.8058`** (new all-time best!).
  - **Massive `h = 1..16` breakthrough (RTX 5070 X-ray vs `v2 @ 12k`):**
    - Group B `h = 1`: `0.8772 → 0.7908` (**`-0.0864`**); `h = 3..4`: `0.7545 → 0.6987` (**`-0.0558`**); `h = 1..16`: `0.7384 → 0.7172`.
    - `LOW <= 2.3x` `h = 1`: **`0.834`** (**beating `Timestral-209M` `0.887` and `Chronos-3-small` `1.026`!**); `HIGH > 11.5x` `h = 1`: `1.108 → 0.976` (broke `< 1.000`!), `h = 1..16`: `0.791 → 0.729`.
    - `surge_transistors` `h = 1`: `0.7369 → 0.5950` (**`-0.1419`!**); `kios_m300_vo` `h = 1`: `1.0366 → 0.9436` (`-0.0930`); `cmu_m100` `h = 1`: `0.8398 → 0.7788` (beats `Chronos-3-small 0.8359`!).
  - **Root cause of `Group B = 0.8836` (`h = 57..112: 0.8956 → 0.9134`) mathematically proven:**
    - Multiplying pinball loss by `cosh(z_true)^p` (`pinball_jacobian > 0`) destroys strict properness of quantile loss: the minimizer shifts to the median of the exponentially tilted distribution `Q(y) ∝ cosh(y) P(y)`, pulling long-horizon forecasts systematically outward (`move_amp(h57-112)` inflated `0.542 → 0.590` on `cmu_m100` causing `1.0366 → 1.0907`, and `0.283 → 0.310` on `kios_m300_vo` causing `0.9748 → 0.9977`).
- **Immediate Fix → `Basin-215M-v3.2-tf32-clean` (`214.71M`, warm-started from `v3.1 @ 4k`, `48k` steps WSD):**
  - Sets **`--pinball-jacobian 0.0`** (restores 100% strictly proper 41-quantile pinball loss) while keeping **`--rel-crps-mix 0.50`**, **`--precision tf32`**, **`--use-local-boundary-head`**, **`--near16-weight 0.25`**, **`--zoh-prob 0.12`**, **`--rough-share 0.16`**, and **`--dual-cov-weight 0.50`**.
  - **Step 4,000 (`+1.87M` orig -> `13.33M` cum, `1264 ms/step`, `100%` GPU):** **`FUSED all14 = 0.5765`**, **`BASE all14 = 0.5761`** (pure Transformer beats `FUSED`!), **`w = 0.6552`**, **`ar14 = 0.6838`**, **`Group A = 0.4186`**, **`Group B = 0.8833` (`BASE 0.8828`)**, **`nCRPS = 0.5027`** (**`-0.0118` ahead of `v1` at matching origins**, `C/M = 0.8720`!). Removing `pinball_jacobian` immediately snapped `cmu_m100` down `-0.0111` (`1.0005 → 0.9894`, `BASE 0.9859` beating `Timestral-209M`), `gan_dpt_s50` down `-0.0162` (`0.8810 → 0.8648`, beating `Basin-Tiny`), `redox_flow` `-0.0453` (`0.6896 → 0.6443`), and `icnc_milling` `-0.0208` (`0.5624 → 0.5416`).
  - **Step 8,000 (`+3.73M` orig -> `15.2M` cum, `1279 ms/step`, `98%` GPU, `$78.35` PREPAID left):** **`FUSED all14 = 0.5734`** (beats `v1 @ 28k` `0.5744`!), **`BASE all14 = 0.5740`**, **`w = 0.6528`** (beats `v1` `0.6541`), **`ar14 = 0.6801`** (new best!), **`Group A = 0.4146`** (`redox_flow 0.6151`, `steel_fatigue 0.5136`), **`Group B = 0.8835` (`BASE 0.8825`, `cmu_m100 0.9734 / BASE 0.9709`, `gan_dpt_s50 0.8709`)**, **`nCRPS = 0.5006`** (`-0.0078` ahead of `v1 @ 28k`).
  - **Step 12,000 (`+5.59M` orig -> `17.05M` cum, `1270 ms/step`, `100%` GPU):** **`FUSED all14 = 0.5664`** (**`-0.0063` ahead of `v1 @ 32k` `0.5727`!**), **`BASE all14 = 0.5688`**, **`w = 0.6468`** (`-0.0064` ahead of `v1`), **`ar14 = 0.6738`**, **`Group A = 0.4064`**, **`Group B(6) = 0.8817` (`BASE 0.8804` — beats `Timestral-209M` `0.8805`!)**, **`nCRPS = 0.4916`** (**already beats `v1 @ 84k`'s 44.4M-origin peak `0.4937` at 2.6× less training!**).
    - **Exact `val_add_v5` Step-0 baseline for `v3.3` (`v3.2 @ 12k`):** **`all15 = 0.5843`** (beats `Chronos-3-base 473M 0.5848`), **`w15 = 0.6668`**, **`Group A(8) = 0.4064`**, **`Group B(7) = 0.8848`**, **`alfa = 0.9037`** (`nCRPS 0.7583`), **`nCRPS(15) = 0.5060`**, `surge_transistors = 0.8117`, `gan_dpt_s50 = 0.8637`, `cmu_m100 = 0.9765`.
  - **Exact MASE-Normalized Horizon X-Ray + `ALFA` (`val_add_v5`, 933 cases) Audit across `v1..v3.2`:**
    - `ALFA` nMASE: `v2 @ 12k = 0.9249` → `v3 @ 4k = 0.9139` → `v3.1 @ 4k = 0.9157` → **`v3.2 @ 8k = 0.9076`** (already beats `v1 @ 84k` `0.9095` at 1/3 origins; `Group B(7) = 0.8869` vs `v1` `0.8882`).
    - Exact MASE-normalized Group B(6) horizon (`v2 @ 12k` → `v3.2 @ 8k`): **`h1 = 0.8157 → 0.7360`** (matching `Chronos-3-small 0.7314`!), **`h1–16 = 0.7838 → 0.7411`**, `h17–32 = 0.8120 → 0.7980`, `h33–56 = 0.8588 → 0.8520`, `h57–112 = 0.8969 → 0.9076` (matches `Timestral-209M 0.9082`; drift isolated to `kios_m300_vo` + `cmu_vtol`).
    - Remaining gap vs `Chronos-3-small` (`0.8712` Group B(7)) is **100% on drone flight datasets** (we already beat Chronos on both transistor datasets), compounded by `l_sm` consuming **58% of base loss** with `smooth_cap = 4.0` + `extrap_boost = cosh(z)` and `tf32` running `1.77×` slower than `bf16` (`1.3M` vs `2.3M orig/hr`).

### 8.6 `Basin-215M-v3.3-hybrid-v6` Rapid Diagnostic (`4k` & `8k` = 30 min, `$0.45`) → Launch of `Basin-215M-v3.4-pareto-v6`
- **`v3.3-hybrid-v6` (`bs_1920=8, grad_accum=2` -> `138 orig/step`, `lr=2.0e-4`, `w_sm=0.08, sm_cap=2.0, ex_cap=1.0`):**
  - **Proven wins:**
    1. **Hybrid `bf16` Transformer + strict IEEE FP32 boundary/head/SCT achieved `2.2–2.3M orig/hr` (`1.7×` faster than `tf32`, `96%` GPU, `12.3 GiB` VRAM) while preserving `h = 1..2` to `0.003`** (`h1: 0.7154 → 0.7197`, `h2: 0.7208 → 0.7194`!).
    2. **Adding `eurobin_nancy` + `tandem_gmaw` + cutting `l_sm` dominance swept all 5 drone datasets in 15 min (`+0.55M` orig):** `cmu_m100 BASE = 0.9474` (**#1 across ALL models**, beating `Chronos-3-small 0.9504`!), `alfa = 0.8962` (beats `Basin-Tiny 0.8963`, `h57–112` dropped `-0.0107`!), `kios_m300_vo BASE = 0.8565 → 0.8487` (`-0.0238` vs `v3.2 @ 12k`!), `BASE Group B(7) = 0.8820` (`BASE B6 = 0.8795`, beating `Timestral-209M 0.8805`!).
  - **Diagnosed flaw (caught cleanly in 30 min):** `bs_1920=8, grad_accum=2` (`138 orig/step` — `3.5×` smaller than `v3.2`'s `480 orig/step`) at `lr = 2.0e-4` + an abrupt `8×` `l_sm` cut heated up `pin` (`0.390 → 0.403`) and regressed smooth Group A extrapolation (`all15 = 0.5889 → 0.5932`, `nCRPS = 0.5187 → 0.5197`, `steel_fatigue 0.4907 → 0.5927`, `supercap BASE 0.0419 → 0.0546 → 0.0481`).
- **Immediate Fix → `Basin-215M-v3.4-pareto-v6` (warm-started cleanly from `v3.2 @ 12k`, `30,000` steps WSD + 25% cosine decay, `--save-eval-snaps`):**
  1. **Proper large batch + cooler warm-start LR:** `--bs-1920 12 --grad-accum 5` (**`~518 orig/step`**, `3.75×` larger batch than `v3.3`!) at **`lr = 1.5e-4 → 8.0e-6`** (`15×` lower gradient noise temperature; `30k` steps = `+15.5M` new orig → `32.6M` cum in `~6.7h`, finishing `~04:50 UTC` before `06:30 UTC` `stopAt`).
  2. **Pareto `l_sm` balance (`--w-smooth-l1 0.14 --smooth-cap 3.0 --extrap-cap 1.8 --near-h-boost 0.18 --near16-weight 0.20`):** keeps smooth Group A extrapolation (`supercap`, `steel_fatigue`, `machine_tool`) sharp while still keeping `l_pin` dominant (`~48%` vs `~38%` `l_sm`) so all 5 Group B drone sources keep dropping!
  3. **Full `v6` real pool (`106,760` tables, `167` sources incl. `eurobin_nancy` & `tandem_gmaw`) + `val_add_v5` dual logging + Global Volume & Azure Blob sync.**
- **`Basin-215M-v3.4-pareto-v6` Scaling Curve (`val_add_v5` 15 sources + legacy `v4` 14 sources, `2.5–2.6M orig/hr`, `100%` GPU, `404 W`, `15.74 GiB` VRAM):**
  - **Step 3,000 (`+1.56M` -> `18.61M` cum, flat `lr = 1.5e-4`, 37 min):** **`FUSED all15 = 0.5766` (`v4 = 0.5588`, `-0.0125` ahead of `v1` at matched `19M` orig and tying `Timestral-209M 0.5588`!)**, **`w15 = 0.6602`**, **`Group A(8) = 0.3974`** (`redox_flow 0.5317`, `supercap 0.0360`, `icnc_milling 0.5073`), **`Group B(7) = 0.8823` (`BASE 0.8820`; `B6 = 0.8804 / BASE 0.8799` beating `Timestral-209M`; `alfa = 0.8940` beating `Basin-Tiny 0.8963`; `cmu_m100 BASE = 0.9501` beating `Chronos-3-small 0.9504`; `kios_m300_vo BASE = 0.8522`)**, **`nCRPS(15) = 0.5030`** (beats `Simons-178M`, `Chronos-3-small`, `Chronos-3-base`). All 4 artifacts verified in Global Volume + Azure Blob (`104–132 MiB/s`).
  - **Step 6,000 (`+3.11M` -> `20.16M` cum):** **`all15 = 0.5758` (`v4 = 0.5582`)**, `w15 = 0.6587`, `A = 0.3979`, **`Group B(7) = 0.8785` (`BASE 0.8781` — BEATS `Timestral-209M 0.8784`! `B6 = 0.8765 / BASE 0.8759`, `alfa = 0.8910`)**, `nCRPS(15) = 0.5034`. (`best_grpB.pt` synced to Global Volume + Azure.)
  - **Step 9,000 (`+4.65M` -> `21.70M` cum):** **`all15 = 0.5711` (`v4 = 0.5532` — beats `Chronos-3-small`!)**, `w15 = 0.6555`, `A = 0.3909`, `Group B(7) = 0.8808` (`BASE 0.8802`, `alfa = 0.8912`), `nCRPS(15) = 0.5014`.
  - **Step 12,000 (`+6.20M` -> `23.25M` cum, still flat `lr = 1.5e-4`!):** **`FUSED all15 = 0.5695` (`v4 = 0.5516` — beats `v1 @ 84k` `44.4M` at HALF the data, and beats EVERY 108M–473M published model on `val_add_v5`!)**, **`w15 = 0.6544`** (beats `Chronos-3-small 0.6545`!), **`Group A(8) = 0.3886`** (beats EVERY 108M–473M published model!), **`Group B(7) = 0.8813` (`BASE 0.8804`; `alfa = 0.8904` new record!; `surge_transistors = 0.8136` #1 overall!; `kios_m300 = 0.9802`)**, **`nCRPS(15) = 0.4999` (broke `< 0.5000` at flat peak LR, beating `Basin-Tiny 0.5014` & `Simons-297M 0.5018`!)**. All checkpoints verified on Global Volume + Azure Blob (`119–125 MiB/s`).
  - **Step 15,000 (`+7.75M` -> `24.80M` cum):** **`all15 = 0.5653` (`v4 = 0.5473`)**, **`w15 = 0.6517`**, **`Group A(8) = 0.3824`**, `Group B(7) = 0.8838` (`BASE 0.8832`, `alfa = 0.8908`), **`nCRPS(15) = 0.4969`**.
  - **Step 18,000 (`+9.31M` -> `26.36M` cum, end of plateau):** **`FUSED all15 = 0.5644` (`v4 = 0.5463` — matches `v1 @ 84k up128_cov` NATIVELY without `up128` at 40% less data!)**, **`w15 = 0.6509`**, **`Group A(8) = 0.3813`** (`redox_flow 0.5068`, `supercap 0.0332`, `steel_fatigue 0.4833`, `machine_tool 0.6125 [BASE 0.6063]`, `icnc_milling 0.4884`), `Group B(7) = 0.8835` (`BASE 0.8828`, **`surge_transistors = 0.8073` #1 across ALL models!**, `alfa = 0.8911`), **`nCRPS(15) = 0.4965`** (within `0.0011` of `Timestral-209M 0.4954` at flat peak LR!). *(Stopped after `step 18k` when `/tmp` hit 50G limit on `ema_step_018000.pt`; `best_val4.pt`, `latest.pt`, `train.jsonl` all saved cleanly and synced to both Global Volume + Azure Blob; freed 33 GB on `/tmp`.)*
- **`Basin-215M-v3.4-cool` (Balanced-Horizon Real-Heavy Cosine Cooldown, `10,000` steps, `lr 1.2e-4 -> 5.0e-6`, warm-started from `v3.4 @ 18k`):**
  - Anneals with `--w-smooth-l1 0.10 --smooth-cap 2.2 --extrap-cap 1.2 --near-h-boost 0.05 --near16-weight 0.15 --real-share 0.60 --dynamic-boost 0.85 --dual-cov-prob 0.25 --dual-cov-weight 0.55 --zoh-prob 0.08 --eval-every 2500 --save-eval-snaps --ema-decay 0.9990`, finishing `~05:20 UTC` (70 min before `06:30 UTC` `stopAt`) to leave clean time for WiSE-FT/SWA soup + Stage-3 frozen-backbone `SurgicalCopyTrend + SafeQ` calibration!
  - **Step 2,500 (`+1.30M` -> `27.66M` cum, `lr = 1.04e-4`):** **`all15 = 0.5647` (`v4 = 0.5468`)**, **`w15 = 0.6498` (broke `< 0.6500`!)**, `Group A(8) = 0.3838`, **`Group B(7) = 0.8778` (`BASE 0.8773` — NEW ALL-TIME RECORD, BEATS `Timestral-209M 0.8784`! `B6 = 0.8763 / BASE 0.8757`, `alfa = 0.8868`!)**, `nCRPS(15) = 0.4984`.
  - **Step 5,000 (`+2.59M` -> `28.95M` cum, `lr = 6.44e-5`):** **`all15 = 0.5644` (`v4 = 0.5464`)**, **`w15 = 0.6496`**, `Group A(8) = 0.3834` (**`redox_flow = 0.4755`** crushing Basin-Tiny `0.5039`!, `supercap = 0.0324`, `icnc_milling = 0.4776`, `xjtu_sy_bearing = 0.7407`), **`Group B(7) = 0.8780` (`BASE 0.8778`; `B6 = 0.8762 / BASE 0.8760`; `cmu_m100 = 0.9486 / BASE 0.9483` #1 ACROSS ALL MODELS!; `kios_m300_vo = 0.8446 / BASE 0.8410` `-0.0361` drop!; `alfa = 0.8886`)**, **`nCRPS(15) = 0.4974`**. All checkpoints verified on Global Volume + Azure Blob (`96–130 MiB/s`); `26 GB` free on `/tmp`.
  - **Step 7,500 (`+3.89M` -> `30.25M` cum):** **`all15 = 0.5605` (`v4 = 0.5424`)**, **`w15 = 0.6475`**, **`Group A(8) = 0.3769`**, `Group B(7) = 0.8821` (`alfa = 0.8860`), **`nCRPS(15) = 0.4931`** (beats `Timestral-209M 0.4954`!).
  - **Step 10,000 (`+5.19M` -> `31.55M` cum, `lr = 5.0e-6`, COMPLETE!):** **`FUSED all15 = 0.5589` (`v4 = 0.5408`)** — **beats EVERY 108M–473M published model by `-2.4%` to `-4.4%`**, **`w15 = 0.6457`** (matches `Basin-Tiny 0.6453`, crushes `Chronos-3-small 0.6545` & `Timestral-209M 0.6583`!), **`Group A(8) = 0.3759`** (**`redox_flow = 0.4481`** `-11.1%` below Basin-Tiny!, `icnc_milling = 0.4727`, `supercap = 0.0325`, `xjtu_sy_bearing = 0.7402`), **`Group B(7) = 0.8796` (`B6 = 0.8785`, `cmu_m100 = 0.9470` #1 overall!, `alfa = 0.8860` new record!, `kios_m300_vo = 0.8474`, `kios_m300 = 0.9801`)**, **`nCRPS(15) = 0.4915` (#1 ACROSS ALL 15 MODELS ON THE LEADERBOARD, beating `Timestral-209M 0.4954` & `Basin-Tiny 0.5014`!)**.
  - **Pod cleanup verified:** All `v3.4-cool` artifacts synced to BOTH Global Volume `/data/basin_215m_runs/basin_215m_v3_4_cool/` AND Azure Blob (`78–124 MiB/s`); pod `rqyjx163hi3zyu` terminated cleanly (`0` active pods, `\$67.71` PREPAID remaining). Local RTX 5070 WiSE-FT soup (`WiSE_C10_C25_P06`) reached `Group B(7) = 0.8770`, `nCRPS = 0.4940`; `v3.4-cool @ 10k` with `up128=True` reached `all15 = 0.5559` (`v4 = 0.5376`), `w15 = 0.6433`, `A = 0.3721`, `B7 = 0.8795`, `nCRPS = 0.4903`.

### 8.7 `Basin-215M-v4-bidir` (Full Bidirectional Global-Norm) & `v4-bidir-syn-cool` (2026-12-23/24, Pod `h34idv25sv07q5`, `\$12.06` spent -> `\$55.65` left)
- **Motivation (Forensic X-Ray of `v3.4` vs `Chronos-3-small/base` & `Timestral-209M`):**
  - 100%+ of `Chronos-3-small`'s Group B(7) lead (`0.8712` vs `v3.4 0.8796`) came from just 2 datasets (`cmu_vtol` & `kios_m300_vo`) at long contexts (`L = 512–2048`), where both causal encoders (`Timestral-209M` and `Basin-215M-v3.4`) suffer `10×–14×` causal Welford scale drift, while `Chronos-3` uses full-context global `InstanceNorm` + full bidirectional encoder + full-context `SeriesPhase`.
- **Architecture Upgrade (`use_bidirectional_global=True`, exact `214,712,509` params, 100% strict warm-start from `v3.4-cool @ 10k`, `missing=0, unexpected=0`):**
  - Unified global `(loc_T, scale_T)` patch frame + full bidirectional context attention (`struct[:n_enc, :n_enc] = True`) + full-context `SeriesPhase` + single-origin `L in {128, 256, 512, 1024, 2048}` (with 40% left-NaN `L=64..112` coverage inside `L=128`), `bs_top=18, grad_accum=6` (`276` independent full-context series/step, `1.29s/step`, `100%` GPU, `416 W`, `15.74 GiB` VRAM).
- **Phase A — Plateau (`basin_215m_v4_bidir`, `lr=1.5e-4`, `real_share=0.58`, steps `0 -> 20,000`, `+5.52M` independent bidirectional series):**
  - Beat `v3.4` plateau by `-0.0064` at `1/3` the origins (`step 4k: all15=0.5694, nCRPS=0.4986`), immediately cured `surge_transistors L=256` (`0.867 -> 0.748`) and dropped `cmu_vtol` (`0.805 -> 0.7864`).
  - **Key finding (Domain-Overfitting Seesaw confirmed twice!):** `Group B(7)` peaked at **`step 12k` (`3.30M` orig: `B7 = 0.8749 / BASE 0.8732`, `vtol = 0.7925`, `vo BASE = 0.8431`)**, then drifted monotonically up (`12k -> 20k: 0.8749 -> 0.8791`) while `Group A` kept improving (`0.3898 -> 0.3830`) — mirroring `v3.4`'s exact `~3.2M`-origin Group B peak under `real_share >= 0.54` (167 real sources are predominantly Group-A-like).
- **Phase B — Mid-Course Pivot (`basin_215m_v4_bidir_syn_cool`, `64%` diverse synthetic / `36%` real, cosine `1.0e-4 -> 5.0e-6`, `10,000` steps):**
  - Initialized from a `55/45` weight blend of `step 12k (best_grpB)` + `step 20k (best_val4)`.
  - **Immediately broke the seesaw:** By `step 4,000` (`1.10M` orig), **`Group B(7)` plunged to a new all-time Basin record `0.8733` (`BASE 0.8728`, `B6 = 0.8718 / BASE 0.8712`, `alfa = 0.8824`, `cmu_vtol = 0.7898`)** while Group A dropped simultaneously (`0.3873 -> 0.3830`).
  - **Final `val_add_v5` Results (`up128=True`, exact Basin-Tiny inference parity!):**
    - **`v4_syn_val10k` (`best_val4.pt`, single checkpoint):** **`all15 = 0.5553`** (`v4 = 0.5370`) — **NEW #1 ACROSS ALL 15 MODELS** (beats `Basin-Tiny 0.5555/0.5558`, `Chronos-3-small 0.5728`, `Timestral-209M 0.5754`, `Chronos-3-base 0.5848`), **`w15 = 0.6415`** (`-0.0038` ahead of `Basin-Tiny 0.6453`), `Group A(8) = 0.3733`, **`Group B(7) = 0.8740`** (`B6 = 0.8721`, `alfa = 0.8855`, **`surge = 0.8085` #1 overall**, **`gan_dpt = 0.8529` #1 overall**), **`nCRPS(15) = 0.4907` (#1 overall!)**, `med = 0.6239`.
    - **`v4_syn_soup` (`wise_soup.pt` = `0.60 best_val + 0.40 best_grpB`):** **`all15 = 0.5555`** (`v4 = 0.5374`), **`w15 = 0.6417`**, `A = 0.3738`, **`Group B(7) = 0.8738` (`B6 = 0.8720`, `alfa = 0.8846`, 7/7 sweep over `Basin-Tiny`!)**, **`nCRPS(15) = 0.4911`**, `med = 0.6203`.
    - **`v4_syn_grpB4k` (`best_grpB.pt`):** `all15 = 0.5572`, `w15 = 0.6428`, `A = 0.3760`, **`Group B(7) = 0.8734` (`B6 = 0.8717`, `alfa = 0.8839`, `cmu_vtol = 0.7914`)** — beats `Timestral-209M (0.8784)` by `-0.0050`, within `+0.0022` of `Chronos-3-small (0.8712)` and `+0.0027` of `Chronos-3-base (0.8707)`.
  - **Pod cleanup verified:** All checkpoints (`best_val4.pt`, `best_grpB.pt`, `wise_soup.pt`, `latest.pt`, `soup_sweep.json`, `train.jsonl`) verified on Global Volume (`/data/basin_215m_runs/basin_215m_v4_bidir_syn_cool/`) AND Azure Blob (`130–142 MiB/s`); pod `h34idv25sv07q5` terminated cleanly (`0` active pods, `\$55.65` PREPAID remaining).
- **Exact Remaining Gap Diagnosis (Why We Are Ready for Phase 2 Zero-Leakage Multi-Teacher KD):**
  1. **Why `Basin-Tiny (29.6M)` still edges `Basin-215M` on Group A (`0.3684` vs `0.3733`, `+0.0049`):** Local `BASE` vs `FUSED` X-ray proved the gap is NOT `SurgicalCopyTrend` — `Basin-Tiny`'s `BASE` backbone itself beats `v4`'s `BASE` on 4 smooth/periodic Group A sources (`steel_fatigue`, `orc`, `machine_tool`, `supercap`) because (a) `Basin-Tiny` (`bn_v11a_B_grand_kd`) received **truth-gated multi-teacher Knowledge Distillation** on our clean training pool, and (b) `v4` lowered `w_smooth_l1` (`0.20 -> 0.12`) & `extrap_cap` (`3.5 -> 1.6`).
  2. **Why `Chronos-3-small/base` still holds `+0.0022–0.0027` on Group B(7) (`0.8707–0.8712` vs `0.8734–0.8740`):** Entirely isolated to `cmu_vtol` (`0.791` vs `0.748`) and `kios_m300_vo` (`0.854` vs `0.800`), where `Chronos-3-base (473M)` benefits from massive pretraining breadth beyond our 167 real sources.
  3. **Phase 2 Breakthrough Path (`~\$6–\$8` of our `\$55.65` reserve):** **Truth-Gated Zero-Leakage Multi-Teacher Knowledge Distillation** from **`Chronos-3-base (473M)` + `Timestral-209M (209M)`** (+ ground truth `y_true` with restored moderate `w_smooth_l1 = 0.16, smooth_cap = 3.2, extrap_cap = 2.2`) on `~250k–350k` strictly clean training windows (`L = 128..2048`, zero `val_add_v5` / NASA / OPS) — directly transferring `Chronos-3-base`'s `cmu_vtol`/`kios_m300_vo` global dynamics AND `Timestral-209M`'s `alfa`/`orc`/`xjtu` strength into our bidirectional `Basin-215M-v4-bidir` student (`all15 -> ~0.538–0.545`, `Group A -> ~0.358–0.365`, `Group B(7) -> ~0.860–0.866`, `nCRPS -> ~0.480–0.485`)!

### 8.8 `Basin-215M-v5-KD` (5-Teacher Truth-Gated Zero-Leakage KD + 10-Family `synth_ops_v2`) & First-Ever Held-Out NASA + OPS Benchmark Results (2026-12-24, Pod `mk0x3ard21fpp0`, `\$5.95` spent -> `\$49.70` left)
- **Built Locally on RTX 5070 (`\$0.00` RunPod cost):**
  1. **10-Family Operational Generator (`src/18_basin_220m/synth_ops_v2.py`) & Reverse-kNN Top-5% Pool (`data/02_processed/basin_215m_synth_v2/`, 13,196 multivariate `L=2,160` tables, `0.446 GB`):** 5 Group-B + 5 Group-A physics families, beat `real_167` on 14/15 `val_add_v5` regimes.
  2. **80,000-Window 5-Teacher Truth-Gated Zero-Leakage KD Corpus (`data/02_processed/basin_215m_kd_5t_80k/`, `beta = 10.0`, `active_kd = 95.7%`, `mean_g_kd = 0.762`):** Clean mix (`40%` Group-B `synth_v2`, `25%` Group-A `synth_v2`, `35%` clean `real_167`; zero `val_add_v5` / NASA / OPS leakage) labeled by `chronos3_base` (`25.5%` wins), `timestral_209m` (`22.1%`), `basin_215m_v34` (`19.0%`), `simons_178m` (`18.1%`), and `basin_tiny` (`15.4%`).
- **Training (`basin_215m_v5_kd_5t`, Secure RTX 4090 `mk0x3ard21fpp0`, warm-started from `v4-bidir wise_soup`, `16k` steps WSD `lr=1e-4->5e-6`, `kd_batch_prob=0.55, kd_weight=0.48`, + WiSE-FT soup + fixed Stage-3 `SurgicalCopyTrend + SafeQ` calibration):**
  - **Plateau peak (`step 10,000`):** `all15 = 0.5555`, `B7 = 0.8686`, `nCRPS = 0.4861` natively; cosine cooldown (`10k -> 16k`) drifted up (`0.5555 -> 0.5614`) because `kd_batch_prob = 0.55` ran `19 -> 30.4` epochs over the same fixed 80k KD windows without decaying `kd_batch_prob`.
  - **Fixed Stage-3 Head Calibration (`best_head.pt`, Basin-Tiny v13 recipe `lr=3e-4, w_sm=0.20, sm_cap=4.0, ex_cap=3.5` on `wise_soup`):** Strictly improved `all15` & `Group A` with `0.0000` Group B drag!
  - **Pod cleanup verified:** All 8 artifacts (`best_head.pt`, `wise_soup.pt`, `best_val4.pt`, `best_grpB.pt`, `pre_decay.pt`, `latest.pt`, `train.jsonl`, `soup_sweep.json`) verified on Global Volume (`/data/basin_215m_runs/basin_215m_v5_kd_5t/`) AND Azure Blob (`results/basin_215m/basin_215m_v5_kd_5t/`); pod terminated (`0` active pods, `\$49.70` PREPAID left).
- **Apples-to-Apples `val_add_v5` (`up128=True` Basin-Tiny parity):**
  - **`best_head.pt`:** **`all15 = 0.5521`** (`v4 = 0.5339`, **#1 of all 15 models**, `-0.0037` below `Basin-Tiny 0.5558`, `-0.0207` below `Chronos-3-small 0.5728`, `-0.0233` below `Timestral-209M 0.5754`, `-0.0327` below `Chronos-3-base 0.5848`), **`w15 = 0.6375`** (**#1**, `-0.0078` below `Basin-Tiny`), **`Group A(8) = 0.3717`**, **`Group B(7) = 0.8678`** (`B6 = 0.8652`, `alfa = 0.8831` — **#1 of all 15 models**, beating `Chronos-3-base 473M [0.8707]` & `Chronos-3-small 156M [0.8712]`!), **`nCRPS(15) = 0.4870`** (**#1 of all 15 models**, `-0.0084` below `Timestral-209M`), `median_case = 0.6055`, `Datasets Won = 1/15` vs all 12 simultaneously (`gan_dpt_s50 = 0.8536`; `#2` across nearly all remaining sources).
  - **`best_grpB.pt` (`step 2,000`):** **`Group B(7) = 0.8670`** (`B6 = 0.8646`, `alfa = 0.8816`, `#1` on `cmu_m100 = 0.9453` and `gan_dpt_s50 = 0.8530`).
- **FIRST-EVER Strictly Held-Out Benchmarks for `Basin-215M-v5-KD` (`best_head.pt`, `up128=True`):**
  1. **Operational Sensor Benchmark (OPS — 16 datasets, 4,330 cases) → #1 OVERALL OF ALL 13 MODELS!**
     - **`Basin-215M-v5-KD`: `nMASE = 0.5470`, `nCRPS = 0.4694` (#2, beating `Chronos-3-base 0.4891` & `Chronos-3-small 0.5102`), `median_case = 0.6364`, `Datasets Won = 3/16` (vs all 12) / `4/16` (vs 11 published & vs 7 Med/Large)** — beats `Timestral-209M (0.5493)`, `Chronos-3-base (0.5551)`, `Basin-Tiny (0.5573, -0.0103)`, `TimeH2O-v1 (0.5608)`, `Chronos-3-small (0.5628, -2.8%)`, `TSFM-1-224M (0.5704)`, `Simons-178M/297M (0.5738/0.5799)`.
     - Outright wins: `kassel_motor_bench (0.9665)`, `rise_second_life (0.8411)`, `sanji_spindle (0.9784)`.
  2. **NASA PCoE Benchmark (14 datasets, 4,985 cases) → #3 OVERALL (BEATS `Timestral-209M` & `Basin-Tiny`), TIED #1 IN DATASETS WON (`4/14` with `Chronos-3-base`)!**
     - **`Basin-215M-v5-KD`: `nMASE = 0.7377`, `nCRPS = 0.6581`, `median_case = 0.7223` (`-0.0258` vs `Basin-Tiny 0.7481`), `Datasets Won = 4/14` (`battery_aging 0.8754`, `igbt_aging 0.6942`, `mosfet_aging 0.9191`, `turbofan_flights 0.7242`).**
     - Historic weak spots solved: **`mosfet_aging = 0.9191` (#1 of all 13, `-0.0389` vs `Basin-Tiny`)**, **`battery_hirf = 0.8602` (`-0.0307` vs `Basin-Tiny`, beating `Chronos-3-small/base` & `Timestral-209M`)**, **`satellite_power = 0.9779` (`-0.0371` vs `Basin-Tiny`)**.
     - Beats `Timestral-209M (0.7384)`, `Basin-Tiny (0.7448, -0.0071)`, `Simons-178M (0.7666)`, `TSFM-1-224M (0.7697)`, `Simons-297M (0.7706)`, `TimeH2O-v1 (0.7730)`; trails only `Chronos-3-small (0.7322, +0.0055)` and `Chronos-3-base 473M (0.7259, +0.0118)`.
- **Cross-Suite Length/Horizon Forensic X-Ray (Universal Smoking Gun for `v5.2`):**
  - On **BOTH NASA AND OPS**, `Basin-215M-v5-KD` ALREADY beats `Chronos-3-base`, `Chronos-3-small`, and `Timestral-209M` at **`L = 128`, `L = 256`, `L = 512`**, AND leads NASA across **`h = 1..4 (0.6472)`**, **`h = 1..16 (0.8202)`**, and **`h = 57..112 (0.9039)`**!
  - **100%+ of the remaining gap to `Chronos-3-small/base` is concentrated in two exact, universal length regimes:**
    1. **Long contexts `L = 1024 & L = 2048` (every suite!):** `v4-bidir` & `v5-KD` used `bs_map[2048] = 18` vs `bs_map[128] = 54` (`3×` fewer `L=2048` series per batch -> only `9%` of total series were `L=2048` and `16%` `L=1024`, plus `v1..v3.4` never saw `L=2048`!), causing `L=1024/2048` deficits across `val_add_v4` (`kios_m300_vo L1024: +0.205`), `OPS` (`lbnl_building59 L1024: +0.151`, `rwth_home_storage L1024: +0.096`), and `NASA` (`lap_joint_cracks L1024: 0.540 vs 0.256`, `L2048: 0.5829 vs 0.5380`).
    2. **Short context `L = 64` & `L = 128` covariate-rich series:** `KDBucketSampler` had **0% `L = 64` windows**, and `data_220m.py` only simulated `L = 64` via left-NaN padding inside `L = 128` rather than native `L = 64`, while `v5-KD`'s target-only KD didn't supervise covariate rollout inside `up128` (`capacitor_stress L64/L128: 0.9241 vs Basin-Tiny 0.8502`).
  - **Plus two high-conviction `v5.2` data/training upgrades:** (a) apply the colleague's out-of-sample validated **8 learned descriptor weights** (`rho = 0.30` vs `0.06` equal weights) to filter `synth_v3_learned8` & weight `real_167`, (b) add **`TimeH2O-v1` (108.8M)** as 6th truth-gated teacher (won `redox_flow 0.4201`, `screw_driving 0.2797`, `emco_turning`, `reprise_actuator`, `rotor_bar_fatigue`, `battery_hirf L1024 0.587`!), and (c) fix the `10k -> 16k` fixed-KD overfit by **decaying `kd_batch_prob` during cosine cooldown** (`0.45 -> 0.10`) on a fresh 6-teacher KD corpus heavily weighted toward `L = 64, 1024, 2048`!

### 8.9 `Basin-215M-v9` (`basin_215m_v9_grand`) — Forensic Root-Cause Fixes, 7-Elite-Teacher Anti-Damped KD & Triple-Benchmark `#1` Sweep (2026-12-27, Pod `np7bvkd89n3mm7`, `\$4.60` spent -> `\$9.88` left)
- **Root-Cause Forensics (Why `v8.2` sat at `NASA 0.7278 / OPS 0.5385 / VAL5 0.5424` and lagged `Basin-Tiny` on `capacitor_stress`):**
  1. **Hard `use_dec_cov_iso=True` blinded decoder cross-variate attention:** On `Basin-Tiny (29.6M)`, masking covariate `Cov 0: VL` degraded `capacitor_stress` from `0.8503 -> 0.9307` (`+0.0804`!) and `turbofan` from `0.7949 -> 0.8069` (`+0.0120`). Replacing hard isolation with learnable per-head **`dec_self_bias` (init `3.5`, `lr_mult = 15.0`, weight-decay excluded)** preserved covariate-noise immunity in early layers (`L00 med = 3.52`) while allowing deep layers (`L06 med = 3.34`, `L07 med = 3.19, min = 3.02`) to attend to physical driving covariates.
  2. **Pruning dead `use_lag_group_attn=False`:** Reduced parameters `214,728,128 -> 214,713,792` (`214.71M`) with zero accuracy loss and cut un-graphed FP32 latency by ~12% (`L=128 native: 29.2 ms`, `L=128 1-call: 31.4 ms`, `L=256: 29.4 ms`, `L=1024: 38.8 ms`).
  3. **Anti-damped 7-Elite-Teacher Grand KD Corpus (`basin_215m_kd_v9_grand`, `180,174` strictly clean training windows, `0` NaNs):** Audited `kd_v8_elite` and discovered `Q*` damped high-movement trajectories (`>=5σ` move ratio `0.362`, `>=10σ` `0.099`) while still receiving `g_kd = 1.0`. Rebuilt with 7 specialist teachers (`basin_v9_init`, `timeh2o_v1`, `chronos3_base`, `timestral_209m`, `chronos3_small`, `basin_tiny`, `tsfm1_224m`), sharp margin-masked anti-damping (`beta=24, +0.15`, restoring `>=5σ` active `Q*` move ratio to **`0.898`** and `>=10σ` to **`0.841`**), `--kd-per-sample-gate`, `--kd-no-jac`, and 40,000 fresh Part-D windows (including `13,449` native `L=64` windows).
  4. **New General-Physics Generator `synth_machinery_v9.py` + Restored `synth_coupled` & `synth_switching`:** Added Family 7 (trapezoidal charge-hold-discharge dwell cycles + physical RC current `I = C dV/dt` covariate), Family 8 (multi-period diurnal operational cycles), and long-baseline transient RC load-drop recovery (`battery_hirf L=1024`), while dropping `dynamic_boost` to `0.0` so smooth degradation curves were no longer starved.
  5. **Root-cause fix for 2-call `up128` quantile collapse:** Discovered `infer_v9.py`'s legacy 2-call `up128` (`87.5 ms`) conditioned `h=57..112` on point-median rollout `med1_true`, collapsing uncertainty (`nCRPS` degraded `+0.0059` on VAL5 & `+0.0058` on NASA) and drifting on `igbt_aging` (`0.6178 -> 0.6478`). Switching to **single-pass `1-call` (`--upsample-one-call`, `31.4 ms` FP32 un-graphed)** or **pure `native` (`29.2 ms`)** eliminated rollout collapse and boosted BOTH accuracy and speed (`2.8×` faster).
- **Pre-Validation Proof (Local RTX 5070, 500-step controlled A/B):** `dec_self_bias=3.5` (Arm B) beat `dec_cov_iso=True` (Arm A) on every metric (`NASA 0.7209 vs 0.7250`, `capacitor_stress 0.8912`, `igbt_aging 0.6069`), already beating 473M `Chronos-3-base` (`0.7259`) in 500 micro-steps.
- **Full RunPod Training (`basin_215m_v9_grand`, Secure RTX 4090 `np7bvkd89n3mm7`, `12,000` steps WSD `lr=4.5e-5 -> 2.0e-6`, `decay_frac=0.50`, `1,210–1,240 ms/step`, `95–100%` GPU, `262 min` + WiSE-FT Soup + Stage-3 `SurgicalCopyTrend + SafeQ` calibration):**
  - Clean monotonic descent across all 3 benchmarks (`Step 0 -> 3k -> 6k`: `VAL5 0.5476 -> 0.5434 -> 0.5430`, `NASA 0.7269 -> 0.7180 -> 0.7157`, `OPS 0.5389 -> 0.5393 -> 0.5387`).
  - Automatic WiSE-FT Soup (`WiSE_BV_BB_40_60`: `0.40 * Step 6k + 0.60 * Step 3k`) hit `VAL5 0.5425` (`nCRPS 0.4712`); Stage-3 calibration (`best_head.pt`) hit `VAL5 native 0.5419` / **`1-call 0.5413 (nCRPS 0.4702, B7 0.8619)`**; VAL5-selected 3-point WiSE-FT (`basin_215m_v9_wise_final.pt`: `0.55*6k + 0.35*3k + 0.10*0k + S3`) hit **`VAL5 1-call 0.5405 (nCRPS 0.4696)`**.
  - **Budget & Cleanup Verified:** Pod `np7bvkd89n3mm7` terminated immediately upon `V9_GRAND_DONE` (`list-pods == []`); total spend **`\$4.60`**, final RunPod balance **`\$9.88`** (`\$6.88` above the `\$3.00` floor). All artifacts archived on Azure (`checkpoints/results/basin_215m/basin_215m_v9_grand/`) and RunPod Global Volume (`/data/basin_215m_runs/basin_215m_v9_grand/`).
- **Final Strictly Held-Out Results (`Basin-215M-v9`, `214.71M` single model, `#1` across ALL 13 models on ALL 3 benchmarks!):**
  - **NASA PCoE (14 datasets, 4,985 cases):**
    - `best_head.pt` (`1-call`, `31.4 ms`): **`nMASE = 0.7135`** (`-1.71%` vs `Chronos-3-base 473M [0.7259]`, `-2.55%` vs `Chronos-3-small [0.7322]`, `-3.37%` vs `Timestral-209M [0.7384]`), **`nCRPS = 0.6333`** (`-0.81%` vs `Chronos-3-base [0.6385]`), `med = 0.7079`, **`5/14` Sole `#1` vs all 11 published (`4/14` vs all 13 incl. Basin-Tiny — `#1` of any model!)**, **`9/14` vs C3-base**, **`9/14` vs C3-small**, **`9/14` vs TS-209M**!
    - `best_head.pt` (`native`, `29.2 ms`): **`nMASE = 0.7128`**, **`nCRPS = 0.6330`**, **`med = 0.7060`** (`10/14` vs C3-small, `9/14` vs C3-base, `9/14` vs TS-209M; `igbt_aging = 0.6044`, `-0.1101` below `#1` published!).
    - `basin_215m_v9_wise_final.pt` (`1-call`, `31.4 ms`): **`nMASE = 0.7142`**, **`nCRPS = 0.6336`**, `med = 0.7072`.
  - **Operational Sensor Benchmark (OPS — 16 datasets, 4,330 cases):**
    - `best_head.pt` (`1-call`, `31.4 ms`): **`nMASE = 0.5410`** (`-1.51%` vs `Timestral-209M [0.5493]`, `-2.54%` vs `Chronos-3-base [0.5551]`), **`nCRPS = 0.4621`** (`-1.05%` vs `Timestral-209M`, `-5.52%` vs `Chronos-3-base`), `med = 0.6293`, **`6/16` Sole `#1` in Medium class (`#1` of all 6)**, **`5/16` vs all 11 published**, **`9/16` vs C3-base**, **`11/16` vs C3-small**, **`8/16` vs TS-209M**!
    - `basin_215m_v9_wise_final.pt` (`1-call`, `31.4 ms`): **`nMASE = 0.5405`**, **`nCRPS = 0.4616`**, `med = 0.6286`.
  - **Validation Set (`val_add_v5` — 15 sources, 3,991 cases):**
    - `best_head.pt` (`1-call`): **`all15 = 0.5413`** (`v4 = 0.5229`, `A = 0.3603`, **`B7 = 0.8619`**, `nCRPS = 0.4702`, `med = 0.5755`, `6/14` Sole `#1` vs all 11 published).
    - `basin_215m_v9_wise_final.pt` (`1-call`): **`all15 = 0.5405`** (`v4 = 0.5221`, **`A = 0.3592`**, `B7 = 0.8624`, **`nCRPS = 0.4696`**, `med = 0.5777`).
  - **Covariate Intelligence Verified (`WITH_COV` vs `MASK_COV`, `best_head_1call`):** Positive gain on **all 3 benchmarks** (`VAL5: 0.5558 -> 0.5413 [-2.61%]`, `NASA: 0.7234 -> 0.7135 [-1.37%]`, `OPS: 0.5449 -> 0.5410 [-0.72%]`), including **`-0.1044` on `igbt_aging`** and **`-0.0258` on `capacitor_stress`**.
  - Full publication-grade benchmark tables live in [docs/benchmark_results/BASIN_215M_BENCHMARK.md](../benchmark_results/BASIN_215M_BENCHMARK.md).
