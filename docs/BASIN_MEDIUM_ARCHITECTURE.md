# Basin-215M (Medium) — Technical Architecture

- **Date:** 2026-12-27
- **Model Category:** Medium Operational Time-Series Foundation Model (`100–250M` parameters, CPU-viable)
- **Model Identifier:** `basin_215m_v9_grand` (`best_head.pt`)
- **Parameter Count:** `214,713,792` (`214.71M`: `214,535,692` Transformer backbone + `178,100` `SurgicalCopyTrend` + `SafeQ` head)
- **Inference Mode:** Single-pass native multivariate (`up128=False`, covariates on) with batched Mirror Symmetry (`[+x, -x]`) and history-bounded `guard` — **no short-context upsampling calls, no ensembling, no per-dataset tuning**
- **Implementation:** [`src/18_basin_220m/model_220m.py`](../src/18_basin_220m/model_220m.py), [`src/15_basin_tiny/surgical_copy_trend.py`](../src/15_basin_tiny/surgical_copy_trend.py), [`src/15_basin_tiny/infer_v9.py`](../src/15_basin_tiny/infer_v9.py), [`src/18_basin_220m/eval_220m_full.py`](../src/18_basin_220m/eval_220m_full.py)
- **Checkpoints:**
  - **Local:** `results/basin_220m/basin_215m_v9_grand/best_head.pt` (`859.0 MB`, SHA-256 `67cbea968a5f3e22baba874943a6869de53dfb92b6fecb425d6a654c7a79b41a`)
  - **Cloud (Azure):** container `checkpoints`, blob `results/basin_215m/basin_215m_v9_grand/best_head.pt`
- **Related Docs:** [Benchmark Results](benchmark_results/BASIN_215M_BENCHMARK.md) · [Basin-Tiny Architecture](BASIN_TINY_ARCHITECTURE.md) · [Operational Sensor Benchmark](benchmark_results/OPERATIONAL_BENCHMARK.md) · [Engineering & Training Log](model_training/BASIN_215M_PLAN.md) · [Training Data & Licences](data_licenses/TRAINING_DATA.md)

---

## 1. Design Philosophy

Basin-215M scales the operational patch-Transformer architecture of [Basin-Tiny](BASIN_TINY_ARCHITECTURE.md) (`29.83M`) up by roughly `7.2×` to **`214.71M` parameters** — targeting maximum accuracy on cyber-physical sensor telemetry while remaining small enough to run without a GPU on a modern desktop CPU (~`0.34 s` per forecast) and fast enough to serve at **`30.0 ms`** in plain PyTorch on a consumer GPU (no custom kernels required).

Rather than simply widening Basin-Tiny, Basin-215M resolves five structural bottlenecks uncovered by controlled ablations across the validation set and scaling curves:
1. **Full-Context Bidirectional Global Normalization (`use_bidirectional_global = True`):** Eliminates the `10–14×` causal Welford scale drift that degrades long-context (`L = 512–2,048`) forecasts on shifting operational regimes, placing all encoder patches in one shared global float64 `asinh` coordinate frame with full bidirectional context attention and full-context `SeriesPhase`.
2. **Finer `p = 16` Patching + Multi-Scale Causal Conv Stem + `LastPatchSkip`:** Doubles temporal resolution (`16` steps per patch instead of `32`) and fuses local multi-scale convolutional features directly into the patch tokenizer, eliminating the need for multi-call short-context upsampling at inference time.
3. **Precision Near-Horizon Boundary Head (`LocalBoundaryHead`):** Predicts steps `h = 1..16` directly in a local step-scale coordinate frame anchored to the exact last observed value in strict IEEE FP32, preventing global-scale quantization error when the initial forecast step is small relative to full-history variance.
4. **Hierarchical Learnable Per-Head Decoder Covariate Gating (`dec_self_bias`):** Replaces hard decoder covariate isolation (which blinded earlier 215M variants to driving covariates such as capacitor bus voltage or IGBT gate stress) with a learnable per-head decoder self-attention bias initialized at `+3.5` (excluded from weight decay, `15×` LR multiplier). Early layers stay conservative (`L00` median `3.52`) to block distractor noise, while deep layers open cleanly (`L06` median `3.34`, `L07` median `3.19`, min `3.02`) to pull useful driving covariate structure into future predictions.
5. **Anti-Damped 7-Teacher Truth-Gated Distillation + Stage-3 `SurgicalCopyTrend` + `SafeQ` Calibration:** Distills complementary strengths across seven specialist teachers on strictly clean training data with sharp anti-damping gates on high-movement trajectories, followed by WiSE-FT weight interpolation and frozen-backbone head calibration.

---

## 2. End-to-End Forward Pass Architecture

```mermaid
flowchart TD
    IN["Raw Multivariate Context (B, V, L <= 2048): Target ch 0 + Covariates ch 1..V-1"] --> NORM["1. Bidirectional Global Float64 InstanceNorm (1e-12 floor + Odd-Symmetric asinh Frame)"]
    NORM --> STEM["2. Multi-Scale Causal Conv Stem + Patch Tokenizer (p = 16): ResidualMLP + Role Embed + LastPatchSkip"]
    STEM --> CONCAT["3. Encoder-Decoder Sequence: Bidirectional Context Patches (N <= 128) + Future Decoder Queries (7)"]
    CONCAT --> TR["4. 16-Layer Multivariate Transformer (d=896, H=14, d_ff=2560): PartialRoPE TimeAttention + 8 Full-Context SeriesPhase GroupAttention (logV + per-head dec_self_bias) + SwiGLU"]
    TR --> HEAD["5. Anchor-Gated 41-Quantile Monotone Head + FP32 LocalBoundaryHead (h = 1..16)"]
    HEAD --> SCT["6. SurgicalCopyTrend + SafeQ Head (178,100 params): Calmness + Self-Check Gates, Pattern Lookup, Linear/Damped/SafeQ Trends, Convex Mixture + Narrowing"]
    NORM -.->|"raw context + global (loc, scale) + local step scale"| SCT
    SCT --> DECODE["7. Exact Float64 sinh Inverse + Slice 9 Quantiles (0.1..0.9) + History Guard -> (B, 9, 112)"]
```

---

## 3. Core Architectural Components

### 3.1 Global Float64 Normalization & Odd-Symmetric `asinh` Coordinate Frame
Industrial sensor recordings span more than 15 orders of magnitude and exhibit heavy-tailed spikes, abrupt switching steps, and multi-sigma wear ramps.
- For each variate $v$, Basin-215M computes exact float64 statistics over the observed history window (`1e-12` variance floor): global mean $\mu_v$, standard deviation $\sigma_v$, local recent step scale $s_{\text{loc},v}$, and exact last observed value $x_{\text{last},v}$.
- Every point enters an exact **odd-symmetric** ($\operatorname{asinh}(-u) = -\operatorname{asinh}(u)$) compressed coordinate frame:
  $$z_t = \operatorname{asinh}\!\left(\frac{x_t - \mu_v}{\sigma_v}\right)$$
- Unlike Basin-Tiny's strictly causal running Welford frame (which shifts scale patch-by-patch as a long context progresses), Basin-215M's bidirectional global frame keeps every patch of the history in one consistent coordinate system, preventing scale mismatch between early and late context segments on long histories (`L = 512–2,048`).

### 3.2 Patch Tokenization (`p = 16`), Multi-Scale Conv Stem & `LastPatchSkip`
- Context length is capped at the most recent **2,048 timesteps** (`max_context_patches = 128` at `patch_size = 16`).
- A lightweight **multi-scale causal convolutional stem** extracts local derivative, slope, and high-frequency ripple features directly at step resolution before patching, complementing the per-patch value, first-difference, local-residual, observation-mask, and frame-geometry features.
- Future forecasting appends `7` learned decoder query tokens (`7 × 16 = 112` exact steps, zero wasted horizon tokens).
- A **`LastPatchSkip`** residual pathway injects the final context patch representation directly into the decoder queries, giving every future query sharp access to the boundary level, slope, and phase right at the forecast origin.

### 3.3 16-Layer Multivariate Transformer Backbone (`d_model = 896`, `14` Heads, `d_ff = 2560`)

Exact architectural configuration (`best_head.pt`):

| Hyperparameter | Basin-Tiny (`29.8M`) | **Basin-215M (`214.7M`)** | Purpose in Basin-215M |
|---|---:|---:|---|
| `num_layers` | `12` | **`16`** | Deeper temporal and cross-variate representation hierarchy |
| `d_model` / `num_heads` / `head_dim` | `384` / `6` / `64` | **`896` / `14` / `64`** | `2.33×` wider hidden state at the same efficient `64`-dim head |
| `d_ff` (SwiGLU) | `992` | **`2,560`** | High-capacity gated feed-forward layers |
| `patch_size` / `max_context_patches` | `16` / `128` (`2,048` steps) | **`16` / `128`** (`2,048` steps) | Fine temporal resolution across full 2,048-step contexts |
| `horizon` | `112` (`7 × 16`) | **`112` (`7 × 16`)** | Exact 7-patch horizon alignment |
| Context attention | Full bidirectional encoder | **Full bidirectional encoder** | Eliminates prefix scale drift; decoder attends to full context |
| `rope_partial_factor` / `rope_theta` | `0.5` / `10000.0` | **`0.5` / `10000.0`** | 50% rotated (lag/phase), 50% unrotated (distance-free level matching) |
| `group_every` | `2` (`6` layers: `1, 3, ..., 11`) | **`2` (`8` layers: `1, 3, ..., 15`)** | Interleaved cross-variate attention |
| Cross-variate self-bias | `logV` + per-head `dec_self_bias` | **`logV` (`scale=0.50, floor=0.05`) + per-head `dec_self_bias`** | Soft, depth-adaptive covariate gating (safe on noise, open on coupled signals) |
| Conv stem / `LastPatchSkip` / `LocalBoundaryHead` | All On | **All On** | Sharp `h = 1..16` boundary precision without short-context upsampling |
| `use_lag_group_attn` | Off (pruned) | **Off (pruned)** | Removed dead lag-attention branch for faster un-graphed inference |
| `apply_v1_self` | `True` | **`True`** | Native `V = 1` gated self-projection on univariate inputs |

- **Time Attention (`FastPartialRoPETimeAttention`):** Pre-norm RMSNorm, QK-RMSNorm, 50% Partial RoPE, `logn` entropy-stabilized query scaling, learnable per-head **Value-Residual skip** from layer 0, and sigmoid output gating (`attended * sigmoid(gate(h_in))`). Encoder tokens attend bidirectionally across the full observed history; decoder tokens attend to all observed encoder tokens and causally across future queries.
- **Cross-Variate Attention (`FastCausalSeriesPhaseGroupAttention`):** Runs on all 8 odd layers (`1, 3, 5, 7, 9, 11, 13, 15`) with full-context `SeriesPhase` rotations to align lagged target–covariate waveforms. Two learned attention-logit biases prevent covariate distraction without blinding the model:
  - **Encoder `logV` self-bias:** scales diagonal self-attention with `softplus(self_bias) + 0.05 + 0.50 * log(V)` so increasing the number of covariates never dilutes the target's self-attention floor.
  - **Decoder per-head `dec_self_bias`:** initialized at `+3.5` and trained with a `15×` learning-rate multiplier (zero weight decay). On `best_head.pt`, the 8 group-attention layers self-organized into a clean depth hierarchy — keeping early layers conservative (`L00` median `3.52`, `L03` median `3.51`) while opening the deepest layers (`L06` median `3.34`, `L07` median `3.19`, min `3.02`) to integrate physical driving covariates (delivering `-0.118` nMASE gain on NASA `igbt_aging` and `-0.025` on `capacitor_stress`).

### 3.4 Anchor-Gated 41-Quantile Head + FP32 `LocalBoundaryHead` (`h = 1..16`)
- **Global 41-Quantile Monotone Head:** Predicts `41` dense quantiles (`0.01..0.99`) in `asinh` space anchored to `z_last`, with cumulative `softplus` Gaussian-spaced increments guaranteeing zero quantile crossing.
- **Strict-FP32 `LocalBoundaryHead`:** When a sensor moves smoothly or shifts only `0.01–0.05 σ` over the first 16 forecast steps, predicting solely in global-scale `bf16` introduces boundary quantization error. `LocalBoundaryHead` operates in **strict IEEE FP32** inside a local recent step-scale frame (`anc_s_loc`) anchored to `anc_last`, smoothly blending high-precision `h = 1..16` boundary deltas into the 41-quantile head before `sinh` decoding.

### 3.5 `SurgicalCopyTrend` + `SafeQ` Head (`178,100` Params)
Shares the same self-checked fusion design as [Basin-Tiny](BASIN_TINY_ARCHITECTURE.md#35-surgicalcopytrend--safeq-head-153524-params), scaled to `d_model = 896`:
- Splits the `112`-step horizon into `7` blocks of `16` steps and blends `10` candidates — the Transformer base forecast (candidate `0`), `6` calmness- and holdout-self-checked univariate/multivariate pattern-lookup candidates, and `3` un-choked local trends (`32`-step linear, `128`-step damped linear, and strictly curvature-gated `SafeQ` 3×3 ridge quadratic trend) — with a bounded quantile narrowing gate (`<= 0.80`).
- During Stage-3 calibration, 100% of the `214.54M`-parameter backbone is frozen and only the `178,100` `surgical_copy.*` parameters are calibrated so pattern lookup and trend extrapolation complement the backbone without distorting its learned covariate or regime dynamics.

---

## 4. Training Data & Multi-Stage Training Recipe

Basin-215M was trained strictly on **licence-verified real operational recordings and synthetic operational generators** with **zero overlap** against any held-out benchmark (NASA PCoE 14 datasets, Operational Sensor Benchmark 16 datasets, or `val_add_v5` 15 validation sources). Provenance and licences are recorded in [`docs/data_licenses/TRAINING_DATA.md`](data_licenses/TRAINING_DATA.md) and [`docs/data_licenses/ATTRIBUTIONS.md`](data_licenses/ATTRIBUTIONS.md).

### Training Corpus
| Stream | Composition | Real? |
|---|---|---|
| Real operational tables | `106,760` tables from `167` licence-verified public operational sources (`real_v5`, `real_new_v2`, `real_add_v1..v6` including battery cycling, drone flight telemetry, and tandem welding), with `battery_cap_share = 25%` and `dynamic_boost = 0.0` | Yes |
| Basin SCM tables | `350,000` structural causal model (DAG) tables sampled from Basin's operational synthetic corpus (`pack_scm_350k.py`) | No |
| Curated `synth_v2` operational pool | `13,196` multivariate `L = 2,160` tables across 10 operational families (`synth_ops_v2.py`) | No |
| On-the-fly physics & stochastic generators | `synth_machinery_v9.py` (8 general-physics families: multi-scale ripple, phase-coherent vibration, burst passes, growing ramps/latches, multi-mode knees, transient RC load-drop recovery, trapezoidal charge-hold-discharge RC dwell cycles, multi-period diurnal cycles), `synth_rough_ops.py`, `kernelsynth.py`, `synth_coupled.py`, `synth_switching.py` | No |
| 7-Teacher Anti-Damped Grand KD Corpus | `180,174` strictly clean training windows (`L ∈ {64, 128, 256, 512, 1024, 2048}`, `V ∈ {2, 6}`, `0` NaNs) built with `build_kd_v9_grand.py` from 7 specialist teachers (`basin_v9_init`, `timeh2o_v1`, `chronos3_base`, `timestral_209m`, `chronos3_small`, `basin_tiny`, `tsfm1_224m`) using sharp margin-masked anti-damping (`beta = 24, +0.15`) so high-movement (`>=5σ` / `>=10σ`) ground-truth trajectories are never flattened | Clean train windows |

### Training & Calibration Pipeline (`v9`, [run_v9_grand.sh](../src/18_basin_220m/run_v9_grand.sh))
1. **Multi-Stage Foundation Pretraining (`v1 → v4-bidir → v8 → v9`):** Pretrained across all history lengths `L ∈ {64, 128, 256, 512, 1024, 2048}` (`>37M` cumulative pretraining origins across `v1–v8`), progressively introducing FP32 `LocalBoundaryHead`, bidirectional global normalization, and multi-teacher truth-gated KD.
2. **`v9` Grand Run (`12,000` steps WSD, RTX 4090, `bf16` backbone + strict FP32 boundary/head/loss):**
   - Warm-started from lag-pruned `init_v9_blend_70_20_10_sb35.pt` (`dec_self_bias = 3.5`), trained with WSD schedule (`lr = 4.5e-5 → 2.0e-6`, `warmup = 400`, `decay_frac = 0.50`, `ema_decay = 0.9990`, `bs_1920 = 18 × grad_accum = 6`).
   - Combined truth-gated KD (`kd_batch_prob: 0.55 → 0.45`, `kd_weight = 0.52`, `--kd-per-sample-gate`, `--kd-no-jac`), composite `asinh` pinball + bounded smooth-L1 + relative-CRPS + near-16 boundary loss (`pinball_jacobian = 0.25`, `extrap_cap = 3.5`), conditional covariate-regret hedging (`dual_cov_prob = 0.24`, `dual_cov_weight = 0.32`), and covariate distractor/decoupling/tail-shock/ZOH augmentations.
3. **WiSE-FT Weight-Space Soup (`soup_220m.py`):** Selected strictly on `val_add_v5` (`WiSE_BV_BB_40_60`: `0.40 × Step 6k + 0.60 × Step 3k`), merging the peak Group A and peak Group B checkpoints into a single `214.71M` weight tensor.
4. **Stage-3 Frozen-Backbone Head Calibration (`calibrate_head_220m.py`, `2,400` steps):** Froze all `214.54M` backbone parameters and calibrated only the `178,100`-parameter `SurgicalCopyTrend + SafeQ` head (`lr = 3.0e-4`, `wd = 0.02`), producing the released `best_head.pt` checkpoint.

---

## 5. Inference Recipe & Measured Latency

Basin-215M uses a **single-pass native inference recipe** (`up128 = False`, `eval_220m_full.py --no-up128`):
- **Univariate Padding Parity:** Univariate requests (`covariates = None`) run with one masked all-NaN covariate row (`var_mask = [True, False]`), matching training batches.
- **Single-Pass Batched Mirror Symmetry (`[+x, -x]`):** Batches `+x` and `-x` together in one forward pass and combines `0.5 * (q(+x) - flip(q(-x)))`, guaranteeing exact odd sign symmetry with zero extra sequential calls.
- **Zero Short-Context Upsampling:** Because `p = 16` patching, the multi-scale causal conv stem, and `LocalBoundaryHead` already resolve short contexts natively, Basin-215M runs **1 model call at every history length (`L = 64` through `L = 2,048`)**, eliminating the 3-call autoregressive rollout overhead and quantile collapse of legacy `up128`.
- **History-Bounded Guardrail (`guard`):** Clamps output quantiles to `[low - 4 × spread, high + 4 × spread]` of the finite target history, preserving non-negativity when `low >= 0` and non-positivity when `high <= 0`.

### Real-Case Single-Request Latency (Plain PyTorch, No Custom Kernels or CUDA Graphs)

Measured over real NASA cases (`batch_size = 1`, covariates included, end-to-end history in to quantiles out):

| Hardware & Precision | Median Latency | `L = 64` | `L = 128` | `L = 256` | `L = 512` | `L = 1,024` | `L = 2,048` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPU — RTX 5070 (`float32`, plain PyTorch)** | **`30.0 ms`** | `28.5 ms` | `29.1 ms` | `29.6 ms` | `34.1 ms` | `39.2 ms` | `65.9 ms` |
| **GPU — RTX 5070 (`bf16`, plain PyTorch)** | **`32.5 ms`** | `31.4 ms` | `32.1 ms` | `32.4 ms` | `32.5 ms` | `32.7 ms` | `35.4 ms` |
| **CPU — Ryzen 5 7600X3D (`float32`, 6 threads)** | **`339.5 ms`** | — | — | — | — | — | — |

---

## 6. Headline Benchmark Summary

Basin-215M achieves the lowest overall nMASE and nCRPS across all three test suites — ahead of every medium-class (`100–250M`) peer and the `2.2×`-larger `Chronos-3-base` (`473M`):

| Benchmark | Datasets / Cases | Basin-215M nMASE | Next-Best TSFM nMASE | Basin-215M nCRPS | Full Report |
|---|---:|---:|---|---:|---|
| **NASA PCoE (primary)** | 14 / 4,985 | **0.7128** (`5 of 14` won) | 0.7259 (`Chronos-3-base`, 473M) / 0.7322 (`Chronos-3-small`, 156M) | **0.6330** | [BASIN_215M_BENCHMARK.md](benchmark_results/BASIN_215M_BENCHMARK.md) |
| **Operational Sensor Benchmark** | 16 / 4,330 | **0.5425** (`5 of 16` won) | 0.5493 (`Timestral-209M`, 209M) / 0.5551 (`Chronos-3-base`, 473M) | **0.4631** | [BASIN_215M_BENCHMARK.md](benchmark_results/BASIN_215M_BENCHMARK.md#2-operational-sensor-benchmark-16-datasets-4330-cases) |
| **Validation Set (`val_add_v5`)** | 15 / 3,991 | **0.5419** (`5 of 15` won) | 0.5728 (`Chronos-3-small`, 156M) / 0.5754 (`Timestral-209M`, 209M) | **0.4708** | [BASIN_215M_BENCHMARK.md](benchmark_results/BASIN_215M_BENCHMARK.md#3-validation-set-15-sources-3991-cases) |
