# Basin-Tiny — Technical Architecture

- **Date:** 2026-12-21 *(checkpoint finalized 2026-12-17; inference kernels and release packaging verified 2026-12-18–19)*
- **Model Category:** Tiny Operational Time-Series Foundation Model (`<= 30M` parameters)
- **Model Identifier:** `bn_v13_v11a_safeq_head` (`champion_v13_v11a_safeq.pt` / release folder `basin-tiny/`)
- **Parameter Count:** `29,617,142` (`29.62M`: `29,463,618` Transformer backbone + `153,524` `SurgicalCopyTrend` + `SafeQ` head)
- **Inference Mode:** Single-pass multivariate (`cov`) with batched Mirror Symmetry (`[+x, -x]`), short-context 2× upsampling (`L <= 128`), and history-bounded `guard` — **no ensembling, no test-time covariate-masking mix**
- **Research Implementation:** [`src/15_basin_tiny/model_v9.py`](../src/15_basin_tiny/model_v9.py), [`src/15_basin_tiny/surgical_copy_trend.py`](../src/15_basin_tiny/surgical_copy_trend.py), [`src/15_basin_tiny/infer_v9.py`](../src/15_basin_tiny/infer_v9.py)
- **Production Inference & Kernels:** [`src/16_basin_tiny_kernels/basin_tiny.py`](../src/16_basin_tiny_kernels/basin_tiny.py) (`basin_tiny_full.py`, `basin_tiny_triton.py`, `basin_tiny_pytorch.py`)
- **Related Docs:** [Benchmark Results](benchmark_results/BASIN_TINY_BENCHMARK.md) · [Operational Sensor Benchmark](benchmark_results/OPERATIONAL_BENCHMARK.md) · [Custom Kernel Latency Report](benchmark_results/BASIN_TINY_FULL_LATENCY.md) · [Training Data & Licences](data_licenses/TRAINING_DATA.md)

---

## 1. Design Philosophy

Basin-Tiny is a **29.62M-parameter multivariate probabilistic time-series foundation model** built specifically for **sensor measurements of cyber-physical systems** (bearings, CNC and machining tools, batteries, power electronics, thermal and fluid loops, turbines, and structures under fatigue).

Earlier Basin prototypes explored a larger RWKV-7 linear-attention hybrid (221M–500M parameters; see [`docs/TECHNICAL_OVERVIEW.md`](TECHNICAL_OVERVIEW.md)). When we scaled down to the tiny (`<= 30M`) parameter class and ran controlled head-to-head ablations on real operational sensor telemetry, a specialized **causal multivariate patch Transformer** consistently outperformed the recurrent designs in both accuracy and covariate utilization — and, once paired with custom Triton kernels and CUDA graph replay, achieved **1.0–1.3 ms** median GPU latency per forecast.

Basin-Tiny combines two tightly integrated mechanisms operating in the same strictly causal `asinh` coordinate frame:
1. **A 12-Layer Two-Stream Causal Multivariate Patch Transformer (`29.46M` params):** Uses strictly causal float64 Welford normalization, `p = 32` patching, 50% Partial RoPE, QK-RMSNorm, Value-Residual skip connections, sigmoid output gating, and interleaved **Causal SeriesPhase Cross-Variate Attention** with native univariate (`V = 1`) self-projection.
2. **A Lean Zero-Jitter `SurgicalCopyTrend` + `SafeQ` Head (`0.15M` params):** Fuses the Transformer's base 41-quantile forecast with self-checked exact pattern lookup (univariate and recent-gated multivariate), un-choked local linear and damped trends, and a strictly curvature-gated algebraic 3×3 quadratic trend (`SafeQ`).

---

## 2. End-to-End Forward Pass Architecture

```mermaid
flowchart TD
    IN["Raw Multivariate Context (B, V, L): Target ch 0 + Covariates ch 1..V-1"] --> NORM["1. Causal Float64 Welford InstanceNorm (1e-12 floor + Odd-Symmetric asinh Frame)"]
    NORM --> PATCH["2. Patch Tokenizer (p = 32): 4 step channels + 5 causal frame scalars -> ResidualMLP (133 -> 768 -> 384) + Role Embed"]
    PATCH --> CONCAT["3. Two-Stream Token Sequence: Encoder Context Patches (N <= 64) + Future Decoder Queries (4)"]
    CONCAT --> TR["4. 12-Layer Multivariate Transformer: PartialRoPE TimeAttention + 6 Causal SeriesPhase GroupAttention + SwiGLU (d=384, d_ff=992)"]
    TR --> HEAD["5. Anchor-Gated 41-Quantile Monotone Head: Gaussian-spaced cumulative softplus quantiles in asinh space"]
    HEAD --> SCT["6. SurgicalCopyTrend + SafeQ Head: Calmness + Self-Check Gates, Pattern Lookup, Linear/Damped/SafeQ Trends, Convex Mixture + Narrowing"]
    NORM -.->|"raw context + anchor (loc, scale)"| SCT
    SCT --> DECODE["7. Exact Float64 sinh Inverse + Slice 9 Quantiles (0.1..0.9) + History Guard -> (B, 9, 112)"]
```

---

## 3. Core Architectural Components

### 3.1 Strictly Causal Float64 Welford Normalization & Odd-Symmetric `asinh` Frame
Industrial sensor telemetry spans more than 15 orders of magnitude (from `1e-12` microstrain gauges to `1e+5` W power buses) and contains abrupt spikes, step changes, and heavy-tailed degradation ramps.
- For each variate, Basin-Tiny computes exact **float64 causal running mean ($\mu_k$), standard deviation ($\sigma_k$), mean absolute step ($s_{\text{mase},k}$), and last observed value** up to the end of every patch $k$ using vectorized prefix sums with a `1e-12` variance floor.
- Every value is mapped into a smooth, **100% odd-symmetric** ($\operatorname{asinh}(-u) = -\operatorname{asinh}(u)$) compressed coordinate space:
  $$z_t = \operatorname{asinh}\!\left(\frac{x_t - \mu_k}{\sigma_k}\right)$$
- Unlike plain z-score normalization (which explodes on outliers) or hard clipping (which flattens steep degradation ramps), `asinh` is linear near zero and logarithmic in the tails, preserving both subtle sensor noise and multi-sigma ramps without numerical instability.

### 3.2 Patch Tokenization (`p = 32`) & Two-Stream Multi-Origin Decoding
- Context length is capped at the most recent **2,048 timesteps** (`max_context_patches = 64` at `patch_size = 32`).
- Each `32`-step patch packs `4` per-step channels (`val_causal`, `diff_causal`, `val_local`, `obs_mask`) plus `5` strictly causal frame-geometry scalars (`log_scale_delta`, `loc_shift`, `smooth_snr`, `calm_patch`, `log_n_obs`), yielding `133` features projected through a `ResidualMLP(133 -> 768 -> 384)` and summed with a learned `role_embed` (`target` vs. `covariate`). The causal frame scalars give the Transformer explicit visibility into scale changes and smoothness shifts across the history without any future leakage.
- Future forecasting appends `4` learned decoder query tokens (`4 × 32 = 128` steps, sliced to the `112`-step forecast horizon), each conditioned on the forecast origin's causal frame summary via `origin_stats_proj` (`ResidualMLP(5 -> 384 -> 384)`).
- During training, **multi-origin two-stream causal masking** supervises up to `4` forecast origins simultaneously inside a single window: every decoder block attends strictly to its own causal prefix `[0..s_m]` and never sees future patches, multiplying effective sample efficiency per GPU step with zero leakage.

### 3.3 12-Layer Multivariate Transformer Backbone (`d_model = 384`, `6` Heads, `d_ff = 992`)

Exact hyperparameters from the shipped release (`config.json`):

| Hyperparameter | Value | Purpose |
|---|---:|---|
| `num_layers` | `12` | Deep temporal and cross-variate feature hierarchy |
| `d_model` / `num_heads` / `head_dim` | `384` / `6` / `64` | Compact, high-throughput attention geometry |
| `d_ff` (SwiGLU) | `992` | Gated feed-forward capacity within the `<= 30M` budget |
| `patch_size` / `max_context_patches` | `32` / `64` (`2,048` steps) | Long context coverage in at most `68` temporal tokens (`64 + 4`) |
| `horizon` | `112` steps (`4` future queries) | Focused short- to medium-term operational forecast |
| `rope_partial_factor` / `rope_theta` | `0.5` / `10000.0` | 50% rotated (lag/phase), 50% unrotated (distance-free level matching) |
| `logn_ref_time` | `64.0` | Entropy-stabilized length-invariant attention scaling |
| `group_every` | `2` (`6` layers: `1, 3, 5, 7, 9, 11`) | Interleaved cross-variate attention across encoder and decoder tokens |
| `apply_v1_self` | `True` | Native `V = 1` gated self-projection (no skipped layers on univariate inputs) |
| `norm_eps` | `1e-6` | Pre-norm RMSNorm and QK-RMSNorm numerical floor |

- **Time Attention (`PartialRoPETimeAttention`):** Applies pre-norm RMSNorm, QK-RMSNorm for attention stability, 50% Partial RoPE (leaving half of each head unrotated so distant repeating patterns match without positional decay), `logn` query scaling, a learnable per-head **Value-Residual skip** blending layer-0 values `v_first` into deeper layers, and **sigmoid output gating** (`attended * sigmoid(gate(h_in))`) before `out_proj`.
- **Cross-Variate Attention (`CausalSeriesPhaseGroupAttention`):** Runs after time attention on every second layer (`layers 1, 3, 5, 7, 9, 11`) across all variates on **both encoder and decoder tokens** (ablations showed that keeping decoder cross-variate attention is essential on tightly coupled assets such as capacitors, power semiconductors, and CNC spindles). It computes strictly causal prefix-scan phase rotations (`SeriesPhase`) from encoder patches `0..i` (gathering the origin's last context patch for decoder tokens) so each head can align lagged relationships between covariates and target without future leakage. When `V = 1`, it still executes its gated value projection (`apply_v1_self = True`).

### 3.4 Anchor-Gated 41-Quantile Monotone Output Head
- Predicts `41` dense quantiles spanning `0.01` to `0.99` directly in causal `asinh` space:
  - The median is smoothly anchored to the last observed value (`anchor_init_bias = 0.6`):
    $$z_{0.5} = \sigma(g_{\text{anchor}}) \cdot z_{\text{last}} + \Delta z$$
  - All lower and upper quantiles are constructed via cumulative `softplus` increments weighted by exact Gaussian normal-quantile spacings (`ndtri`), guaranteeing **strict monotonicity (zero quantile crossing)** by construction.
- Predictions are decoded back to physical units via exact float64 `sinh` (clamped to `[-12, 12]`, covering roughly `±81,377 σ`) and sliced to the 9 standard evaluation quantiles `[0.1, 0.2, ..., 0.9]`.

### 3.5 `SurgicalCopyTrend` + `SafeQ` Head (`153,524` Params)
Operates directly in the same causal `asinh` coordinate frame on top of the Transformer's base 41-quantile forecast. It splits the 112-step horizon into `7` blocks of `16` steps and uses a compact MLP (`hidden = 192`) to compute per-step softmax mixture weights across **`10` candidates** plus a bounded quantile narrowing gate (`<= 0.80`):
1. **Base Transformer forecast** (candidate `0`, initialized with strong prior logit `+4.6`).
2. **Univariate & Recent-Gated Multivariate Exact Pattern Lookup** (candidates `1..6`):
   - Log-spaced multi-resolution descriptors (`LOG_LAYOUT = ((64, 1), (48, 4), (48, 16))`) compare the recent context against earlier segments across 3 univariate sharpnesses (`15, 120, 1000`), 1 sharp absolute-level matcher, and 2 multivariate sharpnesses (`25, 250`) weighted by recent-vs-global channel coupling.
   - **Calmness Gate (`calm32 >= 0.06`):** Hard-blocks pattern lookup on flat/calm plateaus so stale historical transients are never falsely copied onto steady states.
   - **Holdout Self-Check Gate:** Replays pattern lookup against the most recent `112` known steps of the history (`err_sc < 0.90` vs. naive, or a tight match `< 0.08` / `< 0.12` on short contexts `L < 224`), preventing jitter injection on i.i.d. noise.
3. **Un-Choked Local Linear, Damped & Safe Quadratic Trends (`SafeQ`, candidates `7..9`):**
   - Fits local `32`-step linear (`tr32`), `128`-step damped linear (`tr128_damp`, damping $\phi = 0.985$), and algebraic 3×3 ridge-regularized **quadratic curvature (`quad128`, exponential damping $e^{-h/96}$)** in un-clamped float64 raw units before mapping into `asinh`.
   - **Strict Curvature Dominance Gate (`SafeQ`):** `quad128` activates only when $R^2_q > 0.88$, its 32-step historical holdout beats naive (`sc_ratio_q < 0.68`), **and** it strictly outperforms the `128`-step linear trend (`sc_ratio_q < 0.92 * sc_ratio128`). This captures smooth accelerating or decelerating wear curves without polynomial overshoot on noisy series.

---

## 4. Training Data & 3-Stage Lineage

Basin-Tiny was trained strictly on **license-verified operational recordings and synthetic operational streams** with **zero overlap** against any evaluation benchmark (NASA PCoE 14 datasets, the 16-dataset Operational Sensor Benchmark, or the 14 held-out validation sources). Full dataset provenance and licences are documented in [`docs/data_licenses/TRAINING_DATA.md`](data_licenses/TRAINING_DATA.md) and [`docs/data_licenses/ATTRIBUTIONS.md`](data_licenses/ATTRIBUTIONS.md).

### Training Streams
| Stream | Composition | Real? |
|---|---|---|
| Real operational tables | `65,374` tables from `92` public operational sources (`real_v5`, `real_new_v2`, `real_add_v1`, `real_add_v2`, `real_add_v3`), augmented with sign-aligned multivariate TSMixup | Yes |
| Basin SCM tables | `60,000` structural causal model (DAG) tables sampled from Basin's operational synthetic corpus | No |
| Coupled KernelSynth | On-the-fly Gaussian-process multivariate streams with shared spectral/trend components (`src/15_basin_tiny/kernelsynth.py`) | No |
| Coupled Physics | On-the-fly coupled dynamical systems, repeating test protocols, and degradation ramps (`src/15_basin_tiny/synth_coupled.py`) | No |

### 3-Stage Training & Calibration Pipeline
1. **Stage 1 — Large-Scale Multi-Origin Pretraining (`31M` cumulative origins):**
   - Trained across context lengths `L ∈ {64, 128, 256, 512, 1024, 1920}` on the 4-stream mix (`42%` real tables, `22%` KernelSynth, `14%` Basin SCM, `22%` Coupled Physics) using a composite `asinh`-space objective (`70%` 41-quantile pinball + `20%` smooth-L1 + `10%` relative MASE, `smooth_cap = 4.0`, near-horizon weighting).
2. **Stage 2 — Mixed-Covariate Mirror Knowledge Distillation & WiSE-FT (`bn_v11a_B_grand_kd`, `24,000` steps):**
   - Distilled a 4-model internal teacher consensus (combining `p = 32`, `p = 16`, encoder-only cross-variate, and bidirectional-encoder teacher variants) into the single `29.61M` student using **Mixed-Covariate Mirror KD**: the soft target blends `0.55 × teacher(with covariates) + 0.45 × teacher(masked covariates)`, paired with dual-pass calibration loss (`dual_cal_prob = 0.25`) and distractor/calm-decouple augmentations.
   - **Why this matters:** Operational covariates are helpful when coupled to the target (e.g., capacitors, thermal loops, machining forces) but can inject noise when uncorrelated or switching abruptly. Mirror KD teaches the single student model to hedge noisy covariates natively in **one standard forward pass**, eliminating any test-time ensembling. Weight-space interpolation (`0.65` distilled SWA + `0.35` Stage-1 base, WiSE-FT) preserved broad out-of-distribution generalization.
3. **Stage 3 — Frozen-Backbone `SafeQ` Head Calibration (`bn_v13_v11a_safeq_head`, `2,100` steps):**
   - Upgraded `SurgicalCopyTrend` to `safe_quad_trend = True` via an exact weight-preserving initialization (`+6,544` parameters, verified `0.0000` step-0 validation drift).
   - Froze 100% of the `29.46M` Transformer backbone and calibrated only `surgical_copy.*` (`153,524` params) with `analog_dropout = 0.0`, improving held-out validation and every reported NASA hold-out metric simultaneously.

---

## 5. Inference Recipe, Custom Kernels & Latency

### 5.1 Deterministic Inference Recipe
All published Basin-Tiny scores and latency timings measure the exact same end-to-end procedure (`history` + optional `covariates` in, `(9, 112)` float32 quantiles out):
- **Univariate Padding Parity:** A univariate request (`covariates = None`) runs with one masked all-NaN covariate row (`var_mask = [True, False]`), matching how single-channel series sit in padded training batches.
- **Batched Mirror Symmetry (`[+x, -x]`):** Every call batches `+x` and `-x` together and combines `0.5 * (q(+x) - flip(q(-x)))`, guaranteeing exact odd sign symmetry at minimal extra cost.
- **Short-Context 2× Upsampling (`L <= 128`):** Contexts of `128` steps or fewer also run a two-step 2× linearly upsampled pass (predicting the first 56 steps across all variates, appending them to the history, re-upsampling, and predicting the remaining 56 steps — 3 model calls total) blended 50/50 with the native forecast (`upsample_w = 0.50`), followed by a cumulative-max quantile monotonicity safeguard (`cummax`).
- **History-Bounded Guardrail (`guard`):** Clamps output quantiles to `[low - 4 × spread, high + 4 × spread]` of the finite target history, preserving non-negativity when `low >= 0` and non-positivity when `high <= 0`.

### 5.2 Unified Release & Three Verified Backends
Basin-Tiny ships through a single entry point, [`src/16_basin_tiny_kernels/basin_tiny.py`](../src/16_basin_tiny_kernels/basin_tiny.py) (`load_model(path)`, `model.forecast(context, covariates)`), which automatically selects the fastest verified backend supported by the host:

| Backend | Implementation | Target Hardware | Median Latency* | Parity Verification |
|---|---|---|---:|---|
| `full` | [`basin_tiny_full.py`](../src/16_basin_tiny_kernels/basin_tiny_full.py) — ~60 custom Triton kernels replayed as per-shape CUDA graphs, concurrent head/backbone streams, zero-copy page-locked host I/O | NVIDIA GPU (Linux / WSL2) | **1.4 ms** (RTX 5070), **2.8 ms** (RTX 4090), **1.0 ms** (RTX 5090) | Bit-identical to research code on every GPU tried, no tolerance: RTX 5070 (NASA 4,985, operational 4,330 and validation 3,058 cases), rented RTX 4090 and RTX 5090 (250 NASA + 250 operational cases each). A request shape for which the kernels do not give plain PyTorch's bits on that GPU runs plain PyTorch recorded as a CUDA graph (RTX 4090: 42 of 44 shapes, RTX 5090: 2 of 44, RTX 5070: none) |
| `triton` | [`basin_tiny_triton.py`](../src/16_basin_tiny_kernels/basin_tiny_triton.py) — same ~60 Triton kernels launched eagerly | NVIDIA GPU (Linux / WSL2) | `3.41 ms` (120-req protocol, RTX 5070) | Same load-time & per-shape self-check against plain PyTorch |
| `pytorch` | [`basin_tiny_pytorch.py`](../src/16_basin_tiny_kernels/basin_tiny_pytorch.py) — self-contained eager PyTorch (`torch` + `numpy` only) | NVIDIA GPU (Windows/Linux) or CPU (any OS) | `19.9 ms` (GPU, bf16) / `72 ms` (CPU Ryzen 5 7600X3D, fp32, 6 threads; 2026-12-28, [all models](benchmark_results/LATENCY_COMPARISON.md)) | Bit-identical reference implementation |
| `pytorch-split` | [`cpu_split.py`](../src/16_basin_tiny_kernels/cpu_split.py) — the `pytorch` implementation with every large float32 matrix product of a history of 1,024 steps or more cut in two and run by two thread teams (a helper thread with its own OpenMP team); tried first on a CPU, kept when a timing at load shows a gain (`BASIN_CPU_SPLIT=0` turns it off) | CPU with two hardware threads per core | median 3 to 7% lower (69.8 ms), 2,048 steps about 20% faster | Bit-identical to `pytorch` at the same number of threads: each product shape is compared once with the whole product; parity 260 of 260 and 64 of 64 batched on the CPU |

<sub>*NASA benchmark median (4,985 cases, batch size 1, history 64–2,048 steps, 0–5 covariates, transfers and guard included) on RTX 5070 under torch 2.12 (2026-12-28; `1.3 ms` on 2026-12-19 with the same kernels, `1.39 ms` under torch 2.14); RTX 4090 (`2.8 ms`) and RTX 5090 (`1.03 ms`) measured over 100 NASA cases; CPU measured over the 4,985 NASA cases. Full breakdown, kernel design, and cross-GPU audits: [`BASIN_TINY_FULL_LATENCY.md`](benchmark_results/BASIN_TINY_FULL_LATENCY.md).</sub>

### 5.3 Per-Length GPU Latency (RTX 5070, 120-Request Protocol)
| History Length (steps) | Model Calls | Plain PyTorch | Triton (eager) | Full Custom (Triton + CUDA Graphs) |
|---:|---:|---:|---:|---:|
| `64` | 3 | `61.6 ms` | `8.6 ms` | **`1.9 ms`** |
| `128` | 3 | `62.3 ms` | `8.7 ms` | **`2.0 ms`** |
| `256` | 1 | `20.8 ms` | `2.8 ms` | **`1.0 ms`** |
| `512` | 1 | `21.1 ms` | `2.9 ms` | **`1.1 ms`** |
| `1,024` | 1 | `21.0 ms` | `3.0 ms` | **`1.2 ms`** |
| `2,048` | 1 | `21.1 ms` | `3.4 ms` | **`1.8 ms`** |

---

## 6. Headline Benchmark Summary

Basin-Tiny achieves the lowest geometric-mean error on both the NASA benchmark and the operational sensor benchmark against all published tiny-class peers and classical baselines:

| Benchmark | Datasets / Cases | Basin-Tiny nMASE | Next-Best TSFM nMASE | Basin-Tiny nCRPS | Full Report |
|---|---:|---:|---:|---:|---|
| **NASA PCoE (primary)** | 14 / 4,985 | **0.7449** | 0.7600 (Timestral-28M) | **0.6672** | [BASIN_TINY_BENCHMARK.md](benchmark_results/BASIN_TINY_BENCHMARK.md) |
| **Operational Sensor Benchmark** | 16 / 4,330 | **0.5573** | 0.5757 (Timestral-28M) | **0.4803** | [OPERATIONAL_BENCHMARK.md](benchmark_results/OPERATIONAL_BENCHMARK.md) |
