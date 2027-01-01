# Basin-Tiny — Technical Architecture

- **Date:** 2026-12-30
- **Model Category:** Tiny Operational Time-Series Foundation Model (`<= 30M` parameters)
- **Model Identifier:** `basin_tiny` (`best_head.pt`)
- **Parameter Count:** `29,832,856` (`29.83M`: `29,679,332` Transformer backbone + `153,524` `SurgicalCopyTrend` + `SafeQ` head)
- **Inference Mode:** Single-pass native multivariate (`up128=False`, covariates on) with batched Mirror Symmetry (`[+x, -x]`) and history-bounded `guard` — **no short-context upsampling calls, no ensembling, no per-dataset tuning**
- **Implementation:** [`src/18_basin_220m/model_220m.py`](../src/18_basin_220m/model_220m.py), [`src/15_basin_tiny/surgical_copy_trend.py`](../src/15_basin_tiny/surgical_copy_trend.py), [`src/15_basin_tiny/infer_v9.py`](../src/15_basin_tiny/infer_v9.py), [`src/18_basin_220m/eval_220m_full.py`](../src/18_basin_220m/eval_220m_full.py)
- **Training & Distillation Scripts:** [`src/18_basin_220m/build_kd_basin_tiny.py`](../src/18_basin_220m/build_kd_basin_tiny.py), [`src/18_basin_220m/run_basin_tiny_train.sh`](../src/18_basin_220m/run_basin_tiny_train.sh), [`src/18_basin_220m/run_basin_tiny_polish.sh`](../src/18_basin_220m/run_basin_tiny_polish.sh)
- **Checkpoints:**
  - **Cloud (Azure):** container `checkpoints`, blob `results/basin_tiny/best_head.pt` (`119.42 MB`, SHA-256 `967abe14e3f5f7d61555281fee1afcf5967d90cb44a817dd71dbee383315dfa7`)
- **Related Docs:** [Benchmark Results](benchmark_results/BASIN_TINY_BENCHMARK.md) · [Basin-215M Architecture](BASIN_MEDIUM_ARCHITECTURE.md) · [Operational Sensor Benchmark](benchmark_results/OPERATIONAL_BENCHMARK.md) · [Training Data & Licences](data_licenses/TRAINING_DATA.md)

---

## 1. Design Philosophy

Basin-Tiny is a **`29.83M`-parameter multivariate probabilistic time-series foundation model** built specifically for **sensor measurements of cyber-physical systems** (bearings, CNC and machining tools, batteries, power electronics, thermal and fluid loops, turbines, and structures under fatigue).

Basin-Tiny uses the **exact same unified bidirectional operational patch-Transformer architecture** as [Basin-215M](BASIN_MEDIUM_ARCHITECTURE.md), scaled cleanly down by `7.2×` (`12` layers, `d_model = 384`, `6` heads, `d_ff = 992`) so it fits into a `119 MB` checkpoint and runs comfortably on a desktop CPU (`60.4 ms` median in plain PyTorch) or edge GPU (`17.3 ms` in plain eager PyTorch, `4.7 ms` with the same operations replayed from CUDA graphs, `4.1 ms` with custom Triton kernels in CUDA graphs).

Five structural mechanisms give Basin-Tiny the forecasting accuracy of models more than an order of magnitude larger — matching `473M` **Chronos-3-base** (`15.9×` larger) on both held-out benchmarks while beating every other `<= 30M` model by a wide margin:
1. **Full-Context Bidirectional Global Normalization (`use_bidirectional_global = True`):** Places the entire observed history (up to `2,048` steps) in a single float64 `asinh` coordinate frame with full bidirectional encoder attention and full-context `SeriesPhase`, eliminating causal scale drift on long shifting regimes.
2. **Fine `p = 16` Patching + Multi-Scale Causal Conv Stem + `LastPatchSkip`:** Resolves high-frequency ripples, switching transients, and short histories (`L = 64–128`) natively in **one single forward pass** — completely eliminating multi-call short-context upsampling at inference time.
3. **Strict-FP32 `LocalBoundaryHead` (`h = 1..16`):** Predicts the first 16 forecast steps directly in a local recent step-scale frame anchored to the exact last observed value in IEEE FP32, preventing global-scale quantization error when near-horizon changes are small relative to full-history variance.
4. **Learnable Per-Head Decoder Covariate Gating (`dec_self_bias`) + Encoder `logV` Self-Bias:** Keeps early cross-variate layers conservative against distractor noise while letting deeper layers selectively open up to physical driving covariates (delivering `-0.067` nMASE gain on NASA `igbt_aging` and `-0.015` on `capacitor_stress`), trained jointly with conditional covariate-regret hedging (`dual_cov`).
5. **Anti-Damped 7-Teacher Distillation (Led by Basin-215M) + Stage-3 `SurgicalCopyTrend` + `SafeQ` Calibration:** Transfers the representational strength of Basin-215M (`214.7M`) and six complementary foundation models into `29.83M` parameters on strictly clean training windows without flattening steep multi-sigma excursions.

---

## 2. End-to-End Forward Pass Architecture

```mermaid
flowchart TD
    IN["Raw Multivariate Context (B, V, L <= 2048): Target ch 0 + Covariates ch 1..V-1"] --> NORM["1. Bidirectional Global Float64 InstanceNorm (1e-12 floor + Odd-Symmetric asinh Frame)"]
    NORM --> STEM["2. Multi-Scale Causal Conv Stem (k=3,7,15,31) + Patch Tokenizer (p = 16): ResidualMLP + Role Embed + LastPatchSkip"]
    STEM --> CONCAT["3. Encoder-Decoder Sequence: Bidirectional Context Patches (N <= 128) + Future Decoder Queries (7)"]
    CONCAT --> TR["4. 12-Layer Multivariate Transformer (d=384, H=6, d_ff=992): PartialRoPE TimeAttention + 6 Full-Context SeriesPhase GroupAttention (logV + per-head dec_self_bias) + SwiGLU"]
    TR --> HEAD["5. Anchor-Gated 41-Quantile Monotone Head + FP32 LocalBoundaryHead (h = 1..16)"]
    HEAD --> SCT["6. SurgicalCopyTrend + SafeQ Head (153,524 params): Calmness + Self-Check Gates, Pattern Lookup, Linear/Damped/SafeQ Trends, Convex Mixture + Narrowing"]
    NORM -.->|"raw context + global (loc, scale) + local step scale"| SCT
    SCT --> DECODE["7. Exact Float64 sinh Inverse + Slice 9 Quantiles (0.1..0.9) + History Guard -> (B, 9, 112)"]
```

---

## 3. Core Architectural Components

### 3.1 Global Float64 Normalization & Odd-Symmetric `asinh` Coordinate Frame
Industrial sensor recordings span more than 15 orders of magnitude and exhibit heavy-tailed spikes, abrupt switching steps, and steep degradation ramps.
- For each variate $v$, Basin-Tiny computes exact float64 statistics over the observed history window (`1e-12` variance floor): global mean $\mu_v$, standard deviation $\sigma_v$, local recent step scale $s_{\text{loc},v}$, and exact last observed value $x_{\text{last},v}$.
- Every point enters an exact **odd-symmetric** ($\operatorname{asinh}(-u) = -\operatorname{asinh}(u)$) compressed coordinate frame:
  $$z_t = \operatorname{asinh}\!\left(\frac{x_t - \mu_v}{\sigma_v}\right)$$
- Unlike plain z-score normalization (which explodes on outliers) or hard clipping (which flattens steep wear ramps), `asinh` stays linear near zero and logarithmic in the tails while keeping every patch of the observed history in one consistent global frame.

### 3.2 Patch Tokenization (`p = 16`), Multi-Scale Conv Stem & `LastPatchSkip`
- Context length is capped at the most recent **2,048 timesteps** (`max_context_patches = 128` at `patch_size = 16`).
- A **multi-scale causal convolutional stem** (`k = 3, 7, 15, 31`) extracts step-resolution derivative, slope, and periodic ripple features before patching, complementing the per-patch value, first-difference, local-residual, observation-mask, and frame-geometry features.
- Future forecasting appends `7` learned decoder query tokens (`7 × 16 = 112` exact steps, zero wasted horizon tokens).
- A **`LastPatchSkip`** residual pathway projects the final context patch directly into the decoder queries, giving every future query sharp access to the boundary level, slope, and phase right at the forecast origin.

### 3.3 12-Layer Multivariate Transformer Backbone (`d_model = 384`, `6` Heads, `d_ff = 992`)

Basin-Tiny and Basin-215M share the exact same `Basin220M` architecture (`src/18_basin_220m/model_220m.py`), differing only in layer count and channel width:

| Hyperparameter | **Basin-Tiny (`29.83M`)** | Basin-215M (`214.71M`) | Purpose |
|---|---:|---:|---|
| `num_layers` | **`12`** | `16` | Deep temporal and cross-variate representation hierarchy |
| `d_model` / `num_heads` / `head_dim` | **`384` / `6` / `64`** | `896` / `14` / `64` | Compact edge-ready attention geometry (`64`-dim heads) |
| `d_ff` (SwiGLU) | **`992`** | `2,560` | Gated feed-forward capacity within the `<= 30M` budget |
| `patch_size` / `max_context_patches` | **`16` / `128`** (`2,048` steps) | `16` / `128` (`2,048` steps) | Fine temporal resolution across full 2,048-step contexts |
| `horizon` | **`112` (`7 × 16`)** | `112` (`7 × 16`) | Exact 7-patch short- to medium-term operational horizon |
| Context attention | **Full bidirectional encoder** | Full bidirectional encoder | Eliminates prefix scale drift; decoder attends to full context |
| `rope_partial_factor` / `rope_theta` | **`0.5` / `10000.0`** | `0.5` / `10000.0` | 50% rotated (lag/phase), 50% unrotated (distance-free level matching) |
| `group_every` | **`2` (`6` layers: `1, 3, 5, 7, 9, 11`)** | `2` (`8` layers: `1, 3, ..., 15`) | Interleaved full-context `SeriesPhase` cross-variate attention |
| Cross-variate self-bias | **`logV` (`scale=0.50, floor=0.05`) + per-head `dec_self_bias`** | Same | Depth-adaptive covariate gating (blocks noise, admits driving signals) |
| Conv stem / `LastPatchSkip` / `LocalBoundaryHead` | **All On (`k=3,7,15,31`)** | All On | Sharp `h = 1..16` boundary precision in a single pass |
| `use_lag_group_attn` | **Off (pruned)** | Off (pruned) | Keeps un-graphed and kernelized inference lean |
| `apply_v1_self` | **`True`** | `True` | Native `V = 1` gated self-projection on univariate inputs |

- **Time Attention (`FastPartialRoPETimeAttention`):** Pre-norm RMSNorm, QK-RMSNorm, 50% Partial RoPE, `logn` entropy-stabilized query scaling, learnable per-head **Value-Residual skip** from layer 0, and sigmoid output gating (`attended * sigmoid(gate(h_in))`). Encoder tokens attend bidirectionally across the full observed history; decoder tokens attend to all observed encoder tokens and causally across future queries.
- **Cross-Variate Attention (`FastCausalSeriesPhaseGroupAttention`):** Runs on all 6 odd layers (`1, 3, 5, 7, 9, 11`) with full-context `SeriesPhase` rotations to align lagged target–covariate waveforms. Encoder `logV` self-bias (`softplus(self_bias) + 0.05 + 0.50 * log(V)`) prevents target dilution as covariates increase, while per-head learnable `dec_self_bias` (initialized at `+3.5`, zero weight decay) lets early layers stay conservative (`blocks.1` median `+0.99`, `blocks.3` median `+1.79`) while deeper layers open cleanly to driving covariates.

### 3.4 Anchor-Gated 41-Quantile Head + FP32 `LocalBoundaryHead` (`h = 1..16`)
- **Global 41-Quantile Monotone Head:** Predicts `41` Gaussian-spaced dense quantiles (`0.01..0.99`) in `asinh` space anchored to `z_last` via cumulative `softplus` increments, guaranteeing strict monotonicity (zero quantile crossing) before exact float64 `sinh` decoding and slicing to `[0.1, 0.2, ..., 0.9]`.
- **Strict-FP32 `LocalBoundaryHead`:** Operates in strict IEEE FP32 inside the local recent step-scale frame (`anc_s_loc`) anchored to `anc_last`, smoothly blending high-precision `h = 1..16` boundary deltas into the 41-quantile head so smooth or slow-moving series preserve precision right at the forecast origin.

### 3.5 `SurgicalCopyTrend` + `SafeQ` Head (`153,524` Params)
Operates directly in the same `asinh` coordinate frame on top of the Transformer's base 41-quantile forecast, splitting the `112`-step horizon into `7` blocks of `16` steps and mixing `10` candidates with a bounded quantile narrowing gate (`<= 0.80`):
1. **Base Transformer forecast** (candidate `0`, initialized with prior logit `+4.6`).
2. **Calmness- & Holdout-Self-Checked Pattern Lookup** (candidates `1..6`): log-spaced multi-resolution univariate and recent-gated multivariate lookup blocked on calm plateaus (`calm32 < 0.06`) and verified against an in-context holdout check so it never injects jitter on noise.
3. **Un-Choked Local Linear, Damped & Safe Quadratic Trends (`SafeQ`, candidates `7..9`):** fits local `32`-step linear, `128`-step damped linear ($\phi = 0.985$), and strictly curvature-gated 3×3 ridge quadratic (`quad128`, activating only when $R^2_q > 0.88$, holdout beats naive, and quadratic beats linear by `>= 8%`).

---

## 4. Training Data & Training Pipeline

Basin-Tiny was trained strictly on **licence-verified real operational recordings and synthetic operational generators** with **zero overlap** against any held-out benchmark (NASA PCoE 14 datasets, Operational Sensor Benchmark 16 datasets, or `val_add_v5` 15 validation sources). Provenance and licences are recorded in [`docs/data_licenses/TRAINING_DATA.md`](data_licenses/TRAINING_DATA.md) and [`docs/data_licenses/ATTRIBUTIONS.md`](data_licenses/ATTRIBUTIONS.md).

### Training Corpus
| Stream | Composition | Real? |
|---|---|---|
| Real operational tables | `106,760` tables from `167` licence-verified public operational sources (`real_v5`, `real_new_v2`, `real_add_v1..v6` including battery cycling, drone flight telemetry, and tandem welding), with `battery_cap_share = 25%` | Yes |
| Basin SCM tables | `350,000` structural causal model (DAG) tables sampled from Basin's operational synthetic corpus (`pack_scm_350k.py`) | No |
| Curated `synth_v2` operational pool | `13,196` multivariate `L = 2,160` tables across 10 operational families (`synth_ops_v2.py`) | No |
| On-the-fly physics & stochastic generators | `synth_machinery_v9.py` (8 general-physics families), `synth_rough_ops.py`, `kernelsynth.py`, `synth_coupled.py`, `synth_switching.py` | No |
| 7-Teacher Anti-Damped KD Corpus | `180,174` strictly clean training windows (`L ∈ {64, 128, 256, 512, 1024, 2048}`, `V ∈ {2, 6}`, `0` NaNs) built with [`build_kd_basin_tiny.py`](../src/18_basin_220m/build_kd_basin_tiny.py) from 7 teachers led by **Basin-215M** (`30.9%` wins, `28.4%` fusion weight) alongside `timeh2o_v1`, `chronos3_base`, `timestral_209m`, `chronos3_small`, `tsfm1_224m`, and an earlier internal Basin teacher (`beta = 24, margin = 0.15`, `>=5σ` movement retention `0.918`, `>=10σ` `0.896`) | Clean train windows |

### 3-Stage Training & Calibration Pipeline (Single RTX 5070, ~9.4 Hours Total)
1. **Stage 1 — From-Scratch Pretraining & Distillation ([`run_basin_tiny_train.sh`](../src/18_basin_220m/run_basin_tiny_train.sh), `60,000` steps / `10.54M` origins):**
   - Trained from random initialization across all context lengths `L ∈ {64, 128, 256, 512, 1024, 2048}` with WSD schedule (`lr = 7.0e-4 → 1.5e-5`, `warmup = 1,000`, `decay_frac = 0.35`, `wd = 0.05`, `ema_decay = 0.9992`, `bs_1920 = 16 × grad_accum = 4`, `bf16` backbone + strict FP32 boundary/head/loss).
   - Combined truth-gated 7-teacher KD (`kd_batch_prob: 0.50 → 0.38`, `kd_weight = 0.52`, `--kd-per-sample-gate`, `--kd-no-jac`), composite `asinh` pinball + bounded smooth-L1 + relative-CRPS + near-16 boundary loss (`pinball_jacobian = 0.25`, `extrap_cap = 3.5`), conditional covariate-regret hedging (`dual_cov_prob = 0.22`, `dual_cov_weight = 0.32`), and covariate distractor/decoupling/tail-shock/ZOH augmentations.
2. **Stage 2 — Lower-LR Distillation Polish & WiSE-FT Soup ([`run_basin_tiny_polish.sh`](../src/18_basin_220m/run_basin_tiny_polish.sh), `22,000` steps / `+3.88M` origins → `14.42M` cumulative):**
   - Warm-started from Stage 1 (`lr = 2.0e-4 → 3.0e-6`, `warmup = 600`, `decay_frac = 0.55`, `wd = 0.04`, `ema_decay = 0.9990`) with stronger conditional covariate-regret hedging (`dual_cov_prob = 0.32`, `dual_cov_weight = 0.45`), stronger covariate perturbation (`distractor = 0.10`, `decoupled = 0.08`, `cov_tail_shock = 0.06`), and deeper 7-teacher distillation (`kd_batch_prob: 0.56 → 0.44`, `kd_weight = 0.55`).
   - Selected **`WiSE_BV_BB_40_60`** (`soup_220m.py`) strictly on `val_add_v5` (`0.40 × best_val4 + 0.60 × best_grpB`).
3. **Stage 3 — Frozen-Backbone Head Calibration (`calibrate_head_220m.py`, `2,400` steps):**
   - Froze 100% of the `29.68M`-parameter backbone and calibrated only the `153,524`-parameter `SurgicalCopyTrend + SafeQ` head (`lr = 3.0e-4`, `wd = 0.02`, `analog_dropout = 0.0`), producing the released `best_head.pt` checkpoint.

---

## 5. Inference Recipe & Measured Latency

Basin-Tiny uses the exact same **single-pass native inference recipe** as Basin-215M (`up128 = False`, `eval_220m_full.py --no-up128`):
- **Univariate Padding Parity:** Univariate requests (`covariates = None`) run with one masked all-NaN covariate row (`var_mask = [True, False]`), matching training batches.
- **Single-Pass Batched Mirror Symmetry (`[+x, -x]`):** Batches `+x` and `-x` together in one forward pass and combines `0.5 * (q(+x) - flip(q(-x)))`, guaranteeing exact odd sign symmetry with zero extra sequential calls.
- **Zero Short-Context Upsampling:** Because `p = 16` patching, the multi-scale causal conv stem, and `LocalBoundaryHead` resolve short contexts natively, Basin-Tiny makes **1 model call at every history length (`L = 64` through `L = 2,048`)**.
- **History-Bounded Guardrail (`guard`):** Clamps output quantiles to `[low - 4 × spread, high + 4 × spread]` of the finite target history, preserving non-negativity when `low >= 0` and non-positivity when `high <= 0`.

### Real-Case Single-Request Latency (Un-Optimized Plain PyTorch Research Code)

Measured over 250 evenly spaced cases of NASA (`120` on CPU) and 250 evenly spaced cases of the operational sensor benchmark (`120` on CPU), `batch_size = 1`, covariates included, end-to-end history in to quantiles out, **plain PyTorch with no custom kernels or CUDA graphs yet**:

| Hardware & Precision | NASA Median (p05–p95) | Operational Sensor Median (p05–p95) | `L = 64` | `L = 128` | `L = 256` | `L = 512` | `L = 1,024` | `L = 2,048` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPU — RTX 5070 (`float32`, plain PyTorch)** | **`26.8 ms`** (`25.6–30.0 ms`) | **`26.6 ms`** (`25.6–28.1 ms`) | `25.7 ms` | `26.4 ms` | `27.0 ms` | `26.8 ms` | `27.0 ms` | `26.9 ms` |
| **GPU — RTX 5070 (`bf16`, plain PyTorch)** | `29.5 ms` (`28.0–32.6 ms`) | `29.1 ms` (`27.9–30.9 ms`) | `29.0 ms` | `28.7 ms` | `29.6 ms` | `30.0 ms` | `29.7 ms` | `29.2 ms` |
| **CPU — Ryzen 5 7600X3D (`float32`, 6 threads)** | **`67.0 ms`** (`35.0–271.2 ms`) | `78.0 ms` (`39.0–342.4 ms`) | `48.9 ms` | `47.2 ms` | `66.7 ms` | `89.1 ms` | `148.6 ms` | `236.7 ms` |

*(Per-length medians shown are from NASA. These are the research code's times; the optimized implementations of
[`src/21_basin_tiny_v2_kernels/`](../src/21_basin_tiny_v2_kernels/) take the times below.)*

### Optimized Implementations (Same Forecasts, Bit for Bit)

Basin-Tiny shares the `Basin220M` architecture of Basin-215M, so the inference code of Basin-215M
([`src/19_basin_215m_kernels/`](../src/19_basin_215m_kernels/)) runs it with four sizes changed. One entry point
(`basin_tiny.py` in the release folder, `load_model(path)`) picks the fastest implementation the machine can run and checks
it against plain PyTorch at load time and on every new request shape. Median time of one forecast over all 4,985 NASA cases
(latency study of 2027-01-01, [LATENCY_COMPARISON.md](benchmark_results/LATENCY_COMPARISON.md); RTX 5070 and Ryzen 5 7600X3D,
float32, 6 CPU threads, `batch_size = 1`, covariates included):

| Implementation | Median (mean, p95) | `L = 64` | `L = 128` | `L = 256` | `L = 512` | `L = 1,024` | `L = 2,048` |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU, `full`: Triton kernels replayed from CUDA graphs | **`3.98 ms`** (`4.9`, `11.7`) | `3.1 ms` | `3.3 ms` | `3.7 ms` | `4.4 ms` | `6.8 ms` | `11.1 ms` |
| GPU, `graph`: plain PyTorch operations replayed from CUDA graphs (no Triton) | `4.44 ms` (`5.4`, `12.5`) | `3.6 ms` | `3.8 ms` | `4.2 ms` | `4.9 ms` | `7.4 ms` | `11.9 ms` |
| GPU, `triton`: generated kernels, launched one by one | `10.3 ms` (`10.8`, `14.8`) | `10.0 ms` | `10.0 ms` | `10.3 ms` | `10.3 ms` | `10.6 ms` | `14.2 ms` |
| GPU, `pytorch`: eager plain PyTorch | `16.6 ms` (`16.6`, `18.2`) | `15.5 ms` | `16.1 ms` | `16.7 ms` | `16.7 ms` | `16.7 ms` | `17.3 ms` |
| CPU, `pytorch`: plain PyTorch (6 threads) | `54.1 ms` (`82.9`, `266`) | `37.9 ms` | `39.1 ms` | `49.0 ms` | `72.1 ms` | `128.3 ms` | `249.2 ms` |

All 13,306 benchmark cases (NASA `4,985`, operational `4,330`, `val_add_v5` `3,991`) give the research code's forecast in every raw
bit with every implementation on the GPU (three calls per case, so that the graphs are replayed), and 260 + 64 parity requests,
fuzzed requests and edge cases on the CPU at 1, 6, 8 and 12 threads. Forecasts of two *different* GPU types differ slightly (cuBLAS
differs); on any one GPU they are plain PyTorch's. The float32 matrix products are 64–72% of the GPU time of a graph and 57% of a CPU
forecast and must stay cuBLAS / MKL calls for the bits to stay, which sets the floor (a float32 product kernel of our own that reproduces MKL's summation order exactly was built and runs at MKL's speed
at these sizes; more CPU threads and extra GPU streams for the layers' small chains were measured too, and only the head's second stream
in the graphs helped): the median NASA forecast is `12.4 GFLOP` of
products. What was tried and the arithmetic of the floor: [`src/21_basin_tiny_v2_kernels/FULL_LOG.md`](../src/21_basin_tiny_v2_kernels/FULL_LOG.md).

---

## 6. Headline Benchmark Summary

Basin-Tiny leads the entire Tiny (`<= 30M`) class by a wide margin across every benchmark and performs **on par with `15.9×`-larger Chronos-3-base (`473M`)** on both strictly held-out suites:

| Benchmark | Datasets / Cases | Basin-Tiny nMASE | Next-Best Tiny TSFM nMASE | Chronos-3-base (473M) nMASE | Basin-Tiny nCRPS | Full Report |
|---|---:|---:|---|---:|---:|---|
| **NASA PCoE (primary)** | 14 / 4,985 | **`0.7264`** (`11 of 14` best) | `0.7600` (`Timestral-28M`, `+4.4%` worse) | `0.7259` | **`0.6445`** | [BASIN_TINY_BENCHMARK.md](benchmark_results/BASIN_TINY_BENCHMARK.md) |
| **Operational Sensor Benchmark** | 16 / 4,330 | **`0.5551`** (`6 of 16` best) | `0.5757` (`Timestral-28M`, `+3.6%` worse) | `0.5551` (`0.4891` nCRPS) | **`0.4764`** | [BASIN_TINY_BENCHMARK.md](benchmark_results/BASIN_TINY_BENCHMARK.md#2-operational-sensor-benchmark-16-datasets-4330-cases) |
| **Validation Set (`val_add_v5`)** | 15 / 3,991 | **`0.5579`** (`8 of 15` best) | `0.5880` (`Simons-25M`, `+5.1%` worse) | `0.5848` | **`0.4875`** | [BASIN_TINY_BENCHMARK.md](benchmark_results/BASIN_TINY_BENCHMARK.md#3-validation-set-15-sources-3991-cases) |
