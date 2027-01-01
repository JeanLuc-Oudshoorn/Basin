# Stage 20: one latency study of the 15 models of the README table

The README's benchmark table has a column "median time of one forecast" that was measured with different tools, on
different days, for some models not at all. This stage times **every model the same way on this machine** (RTX 5070,
Ryzen 5 7600X3D, WSL2) and gives, per model, up to three numbers:

1. **CPU**: the model on the processor (6 threads, float32).
2. **GPU plain**: the model as its package ships it, in plain PyTorch.
3. **GPU custom**: the model with custom (Triton) kernels, for the models that have such a version.

Every distinct variant a package offers (a fused path that depends on the torch version, a `torch.compile` option, a
supported half precision, ...) is run as one more configuration, so the effect of each is visible on its own. Nothing here
writes a kernel for a competitor: only what a package ships is used, and the configurations that are not the package's
default are marked.

| File | What |
|---|---|
| `latency_all.py` | the harness: times one configuration (`--model --device --config`), lists them (`--list`), prints the results table (`--summary`) |
| `run_all.sh` | resumable driver: runs every configuration, one process each, fastest first, in the right virtual environment |
| `README.md` | this file |

Outputs go to `results/latency_study/` (git-ignored): `<id>.json` (the numbers and the metadata), `<id>.npz` (the time of
every call and the forecasts), `<id>.log`, `run_all.log`, `summary.txt`.

## Run it

In WSL2, with nothing else running on the machine (timings are sensitive to other CPU and GPU work):

```bash
cd "/mnt/e/PyCharm/PyCharm Community Edition 2022.2.3/Projects/Basin"
bash src/20_latency_study/run_all.sh                       # all 50 configurations, about 7.5 hours (see below)
bash src/20_latency_study/run_all.sh --dry-run             # the order, what is done, what is left
bash src/20_latency_study/run_all.sh --device cuda         # the 35 GPU configurations; --device cpu: the 15 CPU ones
bash src/20_latency_study/run_all.sh --only 'chronos3' --skip 'compile'
python src/20_latency_study/latency_all.py --summary --format md   # the table: CPU | GPU plain | GPU custom | others
```

From Windows: `wsl.exe --cd "E:\PyCharm\PyCharm Community Edition 2022.2.3\Projects\Basin" bash src/20_latency_study/run_all.sh`.
Stop it between two configurations with `touch results/latency_study/STOP`; Ctrl-C is safe (a JSON is written only when its
run is over, and the next start repeats that configuration). A configuration that fails is logged (`<id>.failed`, with the
tail of its log) and the run goes on; start the script again to retry those. `--force` repeats finished configurations.
Before each configuration the driver waits (at most 20 minutes, `QUIET_WAIT_MINUTES`) until the GPU is under 10 % and the
Windows host under 30 % CPU, then runs anyway; `--no-quiet-check` turns that off. Every JSON records the machine state at
start and end (`machine_state_start/end`: load average, GPU load and clocks, host CPU load), so a disturbed run can be seen.

One configuration by hand (the thread count of the driver is `OMP_NUM_THREADS`; the harness warns when it differs):

```bash
source ~/projects/basin-runtime/.venv-wsl/bin/activate        # torch 2.12.0+cu130; the torch 2.14 configs: ~/projects/basin-torch214/.venv
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python src/20_latency_study/latency_all.py --model chronos3_tiny --device cuda --config plain
python src/20_latency_study/latency_all.py --model basin_215m --device cpu --limit 250 --out /some/where.json   # 250 evenly spaced cases
python src/20_latency_study/latency_all.py --list              # every configuration, its venv, cases, estimate
```

## The protocol (the one of `src/15_basin_tiny/nasa_latency.py` and stage 14)

* The 4,985 cases of the NASA benchmark (64 to 2,048 steps of history, 0 to 5 covariates, 112 steps ahead). **One case is one
  call, batch size 1**: history (and, for the models that take them, the covariates as history only) in, the 9 x 112
  quantiles (0.1 ... 0.9) out as a numpy array. The timer covers the whole call: conversions, transfers, the forward pass,
  the post-processing, the copy back.
* The GPU is synchronised before the timer starts and after the call. The first call of every input shape (history length,
  number of covariates; 33 shapes in the benchmark) is made once more beforehand and not counted. Exceptions, because the
  package needs more requests before a shape is in steady state: Basin-215M `triton` and `custom` make 3 uncounted calls per
  shape (`basin_215m.py`: the first request builds the caches, the second compiles the plan and records the graph, the third
  replays), the `compile` variants of Chronos-3 make 2. The time of these calls is in the JSON (`timing`), so compile and
  start-up costs are reported separately: `first_shape_warmup_seconds` is the first shape's warm-up (the compile), `build_seconds` the
  imports and model load. Compiled code is cached on disk (`/tmp/torchinductor_<user>` for `torch.compile`, `~/.triton/cache` for
  Triton kernels): the first start of a configuration on a machine pays for it, later ones do not. The smoke-test cache of
  `/tmp/torchinductor_*` was deleted, so the `compile` runs report a cold compile (40 s tiny, 110 s small, 170 s base); delete it again
  before a rerun if the compile time matters.
* **GPU runs: all 4,985 cases.** `torch.cuda.set_per_process_memory_fraction(0.4)` (4.9 GB of the 12 GB card, never shared
  GPU memory), 4 torch threads (as `nasa_latency.py`). **CPU runs:** an even subset of the cases
  (`np.linspace(0, 4984, N).astype(int)`, as `time_model`), 6 torch threads (the 6 physical cores; the processor has 12
  logical ones), `OMP_NUM_THREADS` and `MKL_NUM_THREADS` 6. `N` per model is in `CPU_CASES` of `latency_all.py` and in the
  JSON (`cases`); it is chosen so that a run takes about 15 minutes or less on a quiet machine, never fewer than 250.
  **Holt-Winters and AutoTheta** run as in `nasa_latency.py`: one process, one thread, target only, all 4,985 cases.
* A run over all 4,985 cases is also scored (nMASE, nCRPS, per dataset, as `eval_nasa.summarize_nasa`) and compared with
  the README (`nMASE_matches_readme`, tolerance 0.005): a model that no longer scores as in the README is flagged in the JSON
  and in `--summary`.
* Nothing is downloaded: `HF_HUB_OFFLINE=1`, every model is loaded from the project's cache (`.cache/huggingface`) at its
  `refs/main` snapshot (or its only snapshot); a missing model is an error. Weights are read from drive E: (slow the first
  time: 20 to 130 s for the larger models; the Linux page cache keeps them afterwards).

### Decisions that were mine

* **Covariates per model** (history only, as in the benchmark): Basin `forecast(ctx, cov)`; Chronos-3 and Timestral
  `past_covariates` through the `fakebench_ts.models` adapters (as the holdout stage); TSFM-1 `forecast_panel(..., past_covariates=cov)`;
  **Simons ignores past-only covariates, so they are given as further variates of one jointly forecast multivariate series
  and the target's forecast is read off** (as `nasa_latency.py` and `eval_competitors_all_benchmarks.py`); **TimeH2O ignores
  past covariates** (the package says so); Holt-Winters and AutoTheta use the target only. 99.7 % of the cases have covariates, so the
  covariate path is what is timed.
* **Threads:** 4 on the GPU (as `nasa_latency.py`), 6 on the CPU, 1 for the classical models; no CPU pinning (WSL2 cannot pin
  host cores).
  The driver runs the CPU configurations with `CUDA_VISIBLE_DEVICES` empty, so they cannot touch the GPU.
* **Which code is "plain" and which is "custom":** Basin-Tiny and Basin-215M through their entry points
  (`basin_tiny.load_model(release folder, backend=...)`, `basin_215m.load_model(...)`; `pytorch` is plain, `full` is the Triton
  kernels replayed from CUDA graphs, `triton` the same kernels launched one by one). Chronos-3: plain is the package under torch 2.12, custom is
  the same package under torch 2.14, where it turns its fused path on by itself. The Basin start-up check is on (as shipped).
* **Timestral** `max_context=2048`; **TimeH2O** `batch_size=256` (the package default); Chronos-3 `batch_size=1`,
  `cross_learning=False` (the adapter's settings). Options that change the forecasts (Timestral `symmetric_averaging`, TSFM-1
  `mirror_average=False`, Simons `views=False`, TimeH2O `patch_ensemble=False`) are not used: the timing is of the models as the
  README scores them.

## What the packages ship (read in the venvs' site-packages, 2026-12-28)

| Model (package) | Custom kernels / fast paths found | Package default | Configurations |
|---|---|---|---|
| Basin-Tiny, Basin-215M | own Triton kernels + CUDA graphs (`backend full`), Triton kernels alone (`triton`), plain PyTorch (`pytorch`) | `load_model` picks the fastest that passes its check (`full` on this GPU) | CPU `plain`; GPU `plain`, `triton`, `custom` |
| Chronos-3 tiny / small / base (`chronos-forecasting` 3.0.0) | **a Triton kernel** (`chronos3/kernels.py: qk_finish`, RMS norm + rotary of queries and keys in one pass) and a fused `rms_norm`, switched on by `layers._FUSED` **from torch 2.14** (`CHRONOS3_FUSED=0` switches it off); `Chronos3Pipeline.compile()` (`torch.compile` of the encoder; "batches with a single series run eagerly", but a series with K covariates is K+1 rows, so 99.7 % of the benchmark is compiled) | no kernel under torch 2.12, kernel under 2.14; no compile | GPU `plain` (2.12), `custom` (2.14), `plain_t214` (2.14, kernel off), `kernel_t212` (2.12, `_FUSED` forced on), `compile` (2.12); CPU `plain` |
| Timestral-28M / 209M (`timestral` 1.0.0) | none: SDPA attention, a fused SwiGLU written in plain torch ops; no compile, graph or dtype option (`load_model(dtype=float32)`, "validated in float32") | float32 | GPU `plain`; CPU `plain` |
| TSFM-1-28M / 224M (`predictai-tsfm` 1.0.0) | none; supported precisions `float32` (default) and `bfloat16` (manifest); `mirror_average=True` runs the model on x and -x | float32, mirror average | GPU `plain`, `bf16`; CPU `plain` |
| Simons-25M / 178M / 297M (`simons-forecasting` 0.1.4) | none; `forecast(mixed=...)`: **on a GPU the default is a bf16 autocast trunk** (`mixed=None` means `history.is_cuda`), `mixed=False` runs float32; `views=True` forecasts four transformed views of every series | float32 weights, bf16 trunk on a GPU, float32 on a CPU | GPU `plain` (default), `fp32` (`mixed=False`); CPU `plain` |
| TimeH2O-v1 (`h2ofm` 0.43.1) | **a Triton kernel** for the sequential median-feedback refinement (`timeh2o/_model/_refinement.py`), used automatically on a CUDA GPU with compute capability >= 8 (no switch); float32 only, no compile | kernel on | GPU `plain` (kernel on), `no_kernel` (the package's own predicate `scaler._can_fuse_forecast` replaced by `False`; the forecasts are bit for bit the same); CPU `plain` |
| Holt-Winters, AutoTheta | `statsforecast` compiles its models with numba; CPU only | | CPU `plain` |

No package ships flash-attention, CUDA graphs or a user-facing TF32 switch; they use `F.scaled_dot_product_attention`, whose backend
PyTorch picks (Simons turns TF32 on for one matrix product of its period detection and back off, `simons/periodicity.py`).
Defaults that cost time and change the forecasts are kept as they are, so that the times are those of the models as scored:
Chronos-3 `symmetric_averaging` (two passes) and `context_upsampling`, Timestral `symmetric_averaging`, TSFM-1 `mirror_average`,
Simons `views` (four views per series), TimeH2O `flip_equivariant` and `patch_ensemble`.
**Weights as held on the GPU** (the JSON field `parameter_dtypes_m`, millions of parameters): Chronos-3 holds its encoder in
**float16** (tiny 20.3M fp16 + 4.4M fp32, small 144.4M + 11.2M, base 456.3M + 17.1M: the checkpoint's own dtype), Simons runs a **bf16
autocast** trunk, Basin-Tiny bf16 linear layers, everything else float32. The README footnote says "the published models in
float32"; that is not true for Chronos-3 and Simons on a GPU. On the CPU all of them run float32.

## Reading the results

`python src/20_latency_study/latency_all.py --summary --format md` prints, per model, the median of the three numbers and every
other GPU configuration. In a JSON: `median_ms`, `mean_ms`, `p05_ms`, `p95_ms`, `min_ms`, `max_ms`,
`calls_over_5x_median`, `by_length_median_ms`, `by_covariates_median_ms`, `cases`, `cases_total`, `even_subset`,
`wall_seconds`, `build_seconds`, `timing`, `ratio_to_readme` (median against the README's number where there is one),
`nMASE`/`nCRPS`/`nMASE_matches_readme` (full runs), `dtype`, `parameter_dtypes_m`, `backend`, `startup_check`, `graph_stats`
(Basin `full`: replays, captures, fallbacks), `qk_finish_kernel_built` (Chronos-3: whether its kernel really ran),
`triton_refinement_kernel_active` (TimeH2O), `peak_gpu_allocated_mb`, `peak_gpu_reserved_mb`, `gpu_device_memory_added_mib` (the
process's whole footprint incl. the CUDA context, valid when nothing else changed GPU memory), `peak_rss_mb`, `environment`
(python, torch, triton, every package version, GPU, CPU, threads), `machine_state_start`, `machine_state_end`.

## Time needed and memory (smoke test of 2026-12-28, on a busy machine)

The smoke tests ran while other jobs used the GPU (80 to 97 %) and most CPU threads, so their times are 1.2 to 4 times
those of the README and **only the order of magnitude is usable**. The estimates below scale the smoke per-call times by 0.75
(GPU) and 0.6 (CPU; Basin-Tiny and Basin-215M on the CPU ran 1.7 and 1.6 times slower than the README) and add start-up, 33
shapes of warm-up and scoring; read them as "expected, within a factor of 1.5 either way". Total: **GPU about 4.9 hours, CPU
about 2.5 hours, everything about 7.5 hours** (the smoke times themselves, unscaled, would give 12.5 hours).

Peak GPU memory in the smoke tests, torch allocated / reserved in MB (the CUDA context, about 0.3 to 0.6 GB, comes on top;
all far below the 4.9 GB cap): Basin-Tiny plain 338 / 374, triton 632 / 666, custom 760 / 828; Basin-215M plain 1,084 / 1,214,
triton 1,210 / 1,322, custom 1,245 / 1,522; Timestral-28M 159 / 186, Timestral-209M 875 / 914; Chronos-3 tiny 113 / 148, small 400 / 434,
base 1,032 / 1,076; TSFM-1-28M 154 / 178 (bf16 92 / 114), TSFM-1-224M 925 / 1,010 (bf16 480 / 504); Simons-25M 227 / 260, 178M 828 / 852,
297M 1,326 / 1,386; TimeH2O 530 / 604. A process takes 2 to 3 GB of RAM on the GPU and 1 to 3.5 GB on the CPU (peak RSS).

| Model | Configuration | Device | Venv | Cases | Role | Default? | Est. minutes | What it is |
|---|---|---|---|---:|---|---|---:|---|
| Basin-Tiny (29.8M, `basin_tiny_v2`) | `basin_tiny_v2__cpu_plain` | CPU | default | 4,985 | plain | default | 8 | backend pytorch, float32, 6 threads (added 2026-12-31) |
| Basin-Tiny (29.8M, `basin_tiny_v2`) | `basin_tiny_v2__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | backend pytorch |
| Basin-Tiny (29.8M, `basin_tiny_v2`) | `basin_tiny_v2__gpu_triton` | GPU | default | 4,985 | extra | extra | 2 | backend triton: Triton kernels launched one by one |
| Basin-Tiny (29.8M, `basin_tiny_v2`) | `basin_tiny_v2__gpu_graph` | GPU | option | 4,985 | extra | extra | 1 | backend graph: the operations of plain PyTorch replayed from CUDA graphs, no generated kernel |
| Basin-Tiny (29.8M, `basin_tiny_v2`) | `basin_tiny_v2__gpu_custom` | GPU | default | 4,985 | custom | default | 1 | backend full: Triton kernels replayed from CUDA graphs |
| Basin-Tiny (previous version, 29.6M) | `basin_tiny__cpu_plain` | CPU | default | 4,985 | plain | default | 8 | float32, 6 threads |
| Basin-Tiny | `basin_tiny__cpu_split` | CPU | default | 4,985 | extra | extra | 8 | backend pytorch-split: large products of histories of 1,024 steps or more on two thread teams |
| Basin-Tiny | `basin_tiny__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | backend pytorch |
| Basin-Tiny | `basin_tiny__gpu_triton` | GPU | default | 4,985 | extra | extra | 2 | backend triton: Triton kernels launched one by one |
| Basin-Tiny | `basin_tiny__gpu_custom` | GPU | default | 4,985 | custom | default | 1 | backend full: Triton kernels replayed from CUDA graphs |
| Timestral-28M | `timestral_28m__cpu_plain` | CPU | default | 4,985 | plain | default | 6 | |
| Timestral-28M | `timestral_28m__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | float32 |
| Chronos-3 tiny | `chronos3_tiny__cpu_plain` | CPU | default | 4,985 | plain | default | 12 | |
| Chronos-3 tiny | `chronos3_tiny__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | torch 2.12, no fused path |
| Chronos-3 tiny | `chronos3_tiny__gpu_custom` | GPU | t214 | 4,985 | custom | default | 4 | torch 2.14: fused rms_norm + Triton `qk_finish` |
| Chronos-3 tiny | `chronos3_tiny__gpu_plain_t214` | GPU | t214 | 4,985 | extra | extra | 4 | torch 2.14, `CHRONOS3_FUSED=0` |
| Chronos-3 tiny | `chronos3_tiny__gpu_kernel_t212` | GPU | default | 4,985 | extra | extra | 4 | torch 2.12, `_FUSED` forced on |
| Chronos-3 tiny | `chronos3_tiny__gpu_compile` | GPU | default | 4,985 | extra | extra | 4 | `Chronos3Pipeline.compile()` (compile 40 s) |
| TSFM-1-28M | `tsfm1_28m__cpu_plain` | CPU | default | 3,500 | plain | default | 12 | |
| TSFM-1-28M | `tsfm1_28m__gpu_plain` | GPU | default | 4,985 | plain | default | 6 | float32, mirror average |
| TSFM-1-28M | `tsfm1_28m__gpu_bf16` | GPU | default | 4,985 | extra | extra | 15 | package option `dtype='bfloat16'` |
| Simons-25M | `simons_25m__cpu_plain` | CPU | default | 4,985 | plain | default | 5 | |
| Simons-25M | `simons_25m__gpu_plain` | GPU | default | 4,985 | plain | default | 2 | bf16 autocast trunk (package default) |
| Simons-25M | `simons_25m__gpu_fp32` | GPU | default | 4,985 | extra | extra | 4 | `mixed=False` |
| Basin-215M | `basin_215m__cpu_plain` | CPU | default | 2,000 | plain | default | 12 | |
| Basin-215M | `basin_215m__cpu_split` | CPU | default | 1,000 | extra | extra | 11 | backend pytorch-split: large products on two thread teams (what `load_model` picks on a CPU with SMT) |
| Basin-215M | `basin_215m__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | backend pytorch |
| Basin-215M | `basin_215m__gpu_triton` | GPU | default | 4,985 | extra | extra | 4 | backend triton |
| Basin-215M | `basin_215m__gpu_custom` | GPU | default | 4,985 | custom | default | 3 | backend full |
| Chronos-3-small | `chronos3_small__cpu_plain` | CPU | default | 900 | plain | default | 12 | |
| Chronos-3-small | `chronos3_small__gpu_plain` | GPU | default | 4,985 | plain | default | 7 | |
| Chronos-3-small | `chronos3_small__gpu_custom` | GPU | t214 | 4,985 | custom | default | 7 | |
| Chronos-3-small | `chronos3_small__gpu_plain_t214` | GPU | t214 | 4,985 | extra | extra | 7 | |
| Chronos-3-small | `chronos3_small__gpu_kernel_t212` | GPU | default | 4,985 | extra | extra | 7 | |
| Chronos-3-small | `chronos3_small__gpu_compile` | GPU | default | 4,985 | extra | extra | 8 | compile 110 s |
| Timestral-209M | `timestral_209m__cpu_plain` | CPU | default | 1,500 | plain | default | 12 | |
| Timestral-209M | `timestral_209m__gpu_plain` | GPU | default | 4,985 | plain | default | 8 | float32 |
| Simons-178M | `simons_178m__cpu_plain` | CPU | default | 3,000 | plain | default | 12 | |
| Simons-178M | `simons_178m__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | |
| Simons-178M | `simons_178m__gpu_fp32` | GPU | default | 4,985 | extra | extra | 4 | |
| TSFM-1-224M | `tsfm1_224m__cpu_plain` | CPU | default | 800 | plain | default | 12 | |
| TSFM-1-224M | `tsfm1_224m__gpu_plain` | GPU | default | 4,985 | plain | default | 22 | |
| TSFM-1-224M | `tsfm1_224m__gpu_bf16` | GPU | default | 4,985 | extra | extra | 20 | |
| TimeH2O-v1 | `timeh2o_v1__cpu_plain` | CPU | default | 900 | plain | default | 12 | |
| TimeH2O-v1 | `timeh2o_v1__gpu_plain` | GPU | default | 4,985 | plain | default | 18 | its Triton refinement kernel on (default) |
| TimeH2O-v1 | `timeh2o_v1__gpu_no_kernel` | GPU | default | 4,985 | extra | extra | 20 | that kernel off |
| Chronos-3-base | `chronos3_base__cpu_plain` | CPU | default | 250 | plain | default | 14 | 2 to 4 s per call |
| Chronos-3-base | `chronos3_base__gpu_plain` | GPU | default | 4,985 | plain | default | 20 | |
| Chronos-3-base | `chronos3_base__gpu_custom` | GPU | t214 | 4,985 | custom | default | 20 | |
| Chronos-3-base | `chronos3_base__gpu_plain_t214` | GPU | t214 | 4,985 | extra | extra | 20 | |
| Chronos-3-base | `chronos3_base__gpu_kernel_t212` | GPU | default | 4,985 | extra | extra | 20 | |
| Chronos-3-base | `chronos3_base__gpu_compile` | GPU | default | 4,985 | extra | extra | 11 | compile 170 s |
| Simons-297M | `simons_297m__cpu_plain` | CPU | default | 1,000 | plain | default | 12 | |
| Simons-297M | `simons_297m__gpu_plain` | GPU | default | 4,985 | plain | default | 4 | |
| Simons-297M | `simons_297m__gpu_fp32` | GPU | default | 4,985 | extra | extra | 4 | |
| Holt-Winters | `holtwinters__cpu_plain` | CPU | default | 4,985 | plain | default | 4 | one process; the full run on the busy machine gave 21.0 ms and nMASE 1.0294 |
| AutoTheta | `autotheta__cpu_plain` | CPU | default | 4,985 | plain | default | 6 | one process |

## What was run and verified (2026-12-28)

The first full run, 11:24 to 14:30 on 2026-12-28, with the other jobs on the machine paused: all 50 configurations ran without a failure, one after the other
(`run_all.sh` in three steps: the 19 GPU default configurations, the 15 CPU ones, the 16 variants). Changes against the plan above, made with `LIMITS` (see `run_all.sh`):
the four slowest GPU default runs (Chronos-3-base plain and custom, TSFM-1-224M, TimeH2O-v1) and every variant ran over 1,000 evenly spaced cases, not 4,985; the CPU cases were
reduced for the slower models (TSFM-1-28M 1,500, Basin-215M 1,000, Simons-178M 1,500, Timestral-209M 1,000, Chronos-3-small 600, TSFM-1-224M 500, TimeH2O-v1 600, Simons-297M 600; Chronos-3-base stayed at 250).
Every run over all 4,985 cases was scored: all 22 reproduce the README's nMASE to within 0.005. No run started with a loaded host or GPU (`machine_state_start`). The forecasts of the Basin variants
(`pytorch`, `triton`, `full`) are bit for bit the same, and TimeH2O's with and without its kernel; the Chronos-3 variants differ by rounding. Results: `docs/benchmark_results/LATENCY_COMPARISON.md`;
`report_tables.py` prints its tables.

Not verified: that the timings are reproducible on another day (one run per configuration; Basin-Tiny with its kernels took 1.39 ms in the study, 1.43 ms in an interleaved A/B on the same machine, 1.30 ms on 2026-12-19).

## Basin-Tiny (29.8M) in its own session (2027-01-01)

The new Basin-Tiny (`basin_tiny_v2`) and its fastest peer Simons-25M were run together, 23:28 to 23:48 on 2027-01-01, one configuration after
the other (`bash src/20_latency_study/run_all.sh --only 'basin_tiny_v2|simons_25m' --force`; all 4,985 NASA cases for each of the 8 configurations,
the scores reproduce the README's nMASE). `results/latency_study/` keeps the other models' results of 2026-12-28 and Basin-Tiny's of this session;
Simons-25M's readings of this session are in `results/latency_study/session_20270101/` (beside Basin-Tiny's own), the 2026-12-28 ones are the
Simons-25M files of the main folder, and earlier runs of the same work are in `results/latency_study/prev_*`. That session ran on a quieter machine than the
morning of 2026-12-28 (the idle editor that had kept a quarter of a core busy was closed): Simons-25M read 12.8 ms on the GPU (eager) and 44.2 ms on the CPU against 13.4 and 47.9 ms (-4% and -8%). The eager-GPU
and CPU timings follow the background load of the host and are CPU-bound
in a way the CUDA-graph timings are not, so the ratios to Simons-25M of the same session are the figures to compare
(`docs/benchmark_results/BASIN_TINY_LATENCY.md`); an earlier session of the same day, on a busier machine, read Basin-Tiny at 4.11 / 4.71 / 19.2 / 65.1 ms (kept in `session_20270101_midnight/`).
