# Triton version: optimization log

Second inference version of Basin-215M (`basin_215m_triton.py`): the forecasts of `basin_215m_pytorch.py` (and so of the research code),
bit for bit, with the element-wise work of the 1,600 small kernels of a forecast fused into generated Triton kernels. Work started
2026-12-27 18:00 (WEST) on branch `perf/basin-215m-kernel-optimization`; machine and protocol as in `OPTIMIZATION_LOG.md` (RTX 5070 12 GB in
WSL2, torch 2.12.0+cu130, triton 3.7.0, `bench_latency.py`, 120 real requests, paired interleaved A/B).

## What a Triton version of this model can and cannot be

Basin-Tiny's Triton version takes 3.3 ms. Basin-215M cannot get near that, whatever the kernels: a forecast at 256 steps with 3 covariates is
76 GFLOP of float32 matrix products (16 layers of width 896, feed-forward 2,560), 7.6 ms of GPU time in cuBLAS (10 TFLOP/s of the 31 TFLOP/s
peak of the GPU), against 1.04 ms of kernel time in total for Basin-Tiny, which runs bf16 on tensor cores. Even at 100% of the GPU's peak the
matrix products alone would take 2.5 ms, and the forecasts must stay bit-identical, so TF32 or bf16 products are out. The part that a
kernel stage can attack is the rest: 1,640 CUDA kernels per forecast of which ~1,400 are small, the CPU needs 20 ms to launch them
(`OPTIMIZATION_LOG.md`: 6 us per launch on an idle GPU, 16 to 25 us while the GPU runs matrix products).

**The matrix products stay cuBLAS.** Probe (`triton_gemm_probe.py`): a Triton `tl.dot(..., input_precision="ieee")`
product is a sequential chain of fused multiply-adds and gives the very bits of cuBLAS for some shapes (qkv from 368 rows up, w12 at every
size, gate / out / w3 at 1,620 rows) and not for others (cuBLAS splits K for the small ones), and it is 1.5 to 2.3 times slower than
cuBLAS (qkv at 184 rows: 157 us against 89 us, best of 7 tile shapes; w12 259 against 111 us). A faster GEMM that reproduces the bits is the
one thing that would bring the matrix-product floor down, and it did not materialise.

## Design: record the forward once per shape, fuse what is element-wise, replay the rest

Hand-writing a kernel for every piece of the model (what Basin-Tiny's version did, 129 kernels) was started (a first set of hand-written
layer kernels gave -3.7%) and replaced by a generator, because most of the ~1,400 small kernels are chains of element-wise operations that
only differ in shape, and because the generator carries over to the next stage (CUDA graphs).

* `tape.py` records every ATen operation of the pure forward (a `TorchDispatchMode`) for one shape, folds views (every tensor becomes a
  geometry on the tensor that owns its storage), evaluates what depends on constants only (weights, cached tables), drops what nobody
  reads, and writes the rest as straight-line Python: one call per operation, nothing in between (`Plan`). A variable is deleted after its
  last use. Results of fused kernels live in one shared arena (first fit over their lifetimes), so a forward allocates nothing for them.
* `fuse.py` / `fuse_group.py` find runs of element-wise operations (`add`, `mul`, `div`, `where`, `clamp`, `exp`, `silu`, casts, comparisons,
  ...) and of data movement (`cat`, `stack`, `flip`, `clone`, `index_select`) and generate one Triton kernel per run. A kernel is generated
  from the structure of the run (operations, data types, number of dimensions); sizes, strides, offsets and constants are data, so one
  compiled kernel serves every shape of the same structure (about 130 different kernels cover the 73 shapes of the parity set).
* **The rounding** is that of PyTorch's CUDA kernels: no fused multiply-add (`enable_fp_fusion=False`), IEEE division and square root
  (`tl.div_rn`, `tl.sqrt_rn`; float64 `/` and `tl.sqrt`), libdevice `exp` / `log` / `rsqrt`, `sigmoid` = `1 / (1 + exp(-x))` and
  `silu` = `x / (1 + exp(-x))` as PyTorch writes them, `clamp` and `maximum` that pass a NaN through, a division by a Python scalar or a CPU
  scalar tensor as multiplication by its float32 reciprocal, scalars converted to the compute type (round to nearest) from a float64
  array, no reordering of anything that is summed. What has a reduction order that is not reproduced stays an ATen call: the matrix products,
  `rms_norm`, `scaled_dot_product_attention`, `sum`, `mean`, `cumsum`, `softmax`, `einsum`, `bmm`, `conv1d`.
* **Safety.** The first call of a shape runs the pure model (it builds the shape's caches), the second records and compiles, and before
  the plan is used it is run on two inputs of the same shape (the traced one and one scaled and shifted) and compared, bit for bit, with the
  pure forward. A shape whose fused plan differs is replayed without fusion (and then, if that differs, runs the pure model). Plans of the
  256 most recently used shapes are kept.
* The layer code of the pure module gained one switch, `FUNCTIONAL_OPS`, that the Triton model sets: RoPE and the cross-variate phase written
  without in-place writes (the same arithmetic as before, `cat` instead of `index_select` and `out=`), because an in-place write ends a fused run.
  `parity.py` on the pure model is unchanged (260/260 and 64/64).

## Results

### Clean speed test

2026-12-27, 22:11 to 22:19, nothing else running on the machine (RTX 5070, torch 2.12.0+cu130, WSL2): 120 requests of 64 to 2,048 steps with 0 to 5
covariates, `bench_latency.py`; the chain is `results/basin_215m_kernels/run_clean_bench_triton.sh` (not in git), its log `clean_bench_triton.log`.

| Run | pure PyTorch | Triton | Triton / pure |
|---|---|---|---|
| paired A/B, 12 interleaved passes, median | 21.02 ms | **14.91 ms** | **0.755** (passes 0.735 to 0.769) |
| stand-alone run A: median (mean, p95, min) | 21.63 (27.61, 58.77, 18.01) | 14.77 (20.99, 53.73, 10.79) | 0.683 |
| stand-alone run B: median | 21.15 | 14.93 | 0.706 |

Median by history length, stand-alone run A (run B within 0.4 ms):

| History | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| pure PyTorch | 19.4 | 19.9 | 21.2 | 22.2 | 28.4 | 48.3 |
| Triton | 11.5 | 11.8 | 13.9 | 16.6 | 23.3 | 43.6 |

(The paired figure is the median of the per-request ratios of the interleaved run, so every request counts the same and the long histories, where the Triton version gains least, weigh as much as the short ones; the ratio of the two medians in that same run is 0.709. The paired figure is the one used throughout this log and in `OPTIMIZATION_LOG.md`.)

**Against Basin-Tiny's Triton version, same chain:** 3.35 and 3.14 ms (pure 22.08 ms). Basin-215M's Triton version is 4.5 times slower, not 10% slower: the
fp32 matrix products alone take 7.6 ms of GPU time at 256 steps with 3 covariates (see above), more than Basin-Tiny's whole forecast. What launch work could be
removed is removed; the 10% target was met by the plain PyTorch stage (21.2 to 21.6 ms against Basin-Tiny's 22.1 ms in this chain) and is out of reach for the Triton stage.

### What each step gave

Paired A/B of the version after the step against the pure PyTorch module (the same interleaved protocol as `OPTIMIZATION_LOG.md`; the steps up to
the arena were measured while another program used the GPU, so the ratios are what counts, and they are a little optimistic for the early ones
and pessimistic for the late ones):

| Step | Commit | Paired ratio against the pure module |
|---|---|---|
| hand-written kernels for the layers (RoPE and value mix, gate, SwiGLU), the rest eager | (not kept) | 0.963 |
| the forward recorded and replayed as straight-line Python, views and constants folded | `94c91a4` | 0.988 |
| runs of element-wise operations fused into generated kernels | `94c91a4` | 0.905 |
| data movement (`cat`, `stack`, `flip`, `clone`, `index_select`) read by the kernels | `94c91a4` | 0.886 |
| results in one arena, calls without a per-call allocation, builtin torch calls, RoPE and phase without in-place writes | `155350a` | 0.859 (contended; 0.667 on the fastest request) |
| RoPE and the group rotation as one expression, operations of broadcast shapes in one kernel, 32-bit index arithmetic, dense groups without coordinates | `95ea973` | **0.755** (clean machine) |

Launches per forecast at 256 steps with 3 covariates: 1,640 CUDA kernels (pure) -> about 850 launches (130 ATen / cuBLAS matrix products, 66 norms,
24 attentions, ~110 sums, scans and other reductions, ~240 generated kernels, 50 residual additions, the rest single operations that nothing
neighbours). The GPU time of the generated kernels at 2,048 steps with 5 covariates is 7.8 ms of 125 ms; at 256 steps 0.8 ms.

## Tried and rejected

* **Triton matrix products** (above).
* **Two CPU threads launching** (head on a side stream beside the layers): the WSL2 driver serialises the submissions (two threads need 1.78x the
  time of one for twice the launches).
* **Issuing the head's operations first or last** instead of between the layers: first +5%, last +-0.
* **Hand-written layer kernels** (RoPE and value mix, gate, SwiGLU; bit-identical, 640 of 640 calls): -3.7%; their work is done by the generated
  kernels now.
* **`addmm_` / `F.rms_norm` for the residual add and the phase normalisation**: not bit-identical (`OPTIMIZATION_LOG.md`).
* **Pass-through of RoPE as `x * 1 + y * 0`**: changes the sign of a zero (`-0.0 + +0.0`); the pass-through half is selected with a `where` instead.
* **Reductions in the kernels** (the 63 `sum`s of the head): the order of PyTorch's reduction kernel depends on the row length, the number of
  outputs and the address of each row; Basin-Tiny's reproduction (`_lsum`) covers aligned rows only, the head's rows are 255, 257, 127 long.

## Verification

All on the final code, comparing the raw bits of the float32 forecasts against the research code or the pure module:

* `tape_check.py`: the 260 parity requests, 3 calls each (the third replays the plan): **260 of 260 identical, 73 shapes, all with fused plans**;
* `edge_cases.py --repeat 3`: 15 of 15 (1- and 2-step histories, all NaN, infinities, constants, over-length, float64, strided input);
* `fuzz.py --repeat 3`: **300 of 300** random requests (2 to 2,600 steps, 0 to 7 covariates, gaps, batches, masks) and 150 of 150 single requests,
  each through the research code and the Triton model (3 calls);
* `full_eval.py --repeat 3`, every forecast of the benchmark sets: **NASA 4,985 of 4,985, operational 4,330 of 4,330, validation 3,991 of 3,991 identical in every raw bit**; nMASE / nCRPS 0.712782 / 0.632957, 0.542489 / 0.463087 and 0.541890 / 0.470757, the same for the research code and the Triton version;
* the pure module with the Triton switches off: `parity.py` 260 of 260 and 64 of 64 on the GPU and on the CPU, and the Triton model on a CPU
  (it runs the pure code) 260 of 260 and 64 of 64.

## Evidence for the next stage (CUDA graphs)

`tape_graph_probe.py` captures the replay of a plan (ATen calls, cuBLAS products and generated kernels together) into a CUDA graph. It works, and
the replay returns the very bits of the eager replay. Clean timings of the replay of the plan, eager against graph (RTX 5070, one request each, median of 20; the arena keeps the buffers static):

| History / covariates | plan items | eager replay | graph replay | bits |
|---|---|---|---|---|
| 64 / 0 | 801 | 10.98 ms | 5.30 ms | identical |
| 256 / 3 | 853 | 14.13 ms | 10.07 ms | identical |
| 512 / 5 | 852 | 22.42 ms | 19.71 ms | identical |
| 1,024 / 3 | 852 | 27.09 ms | 24.25 ms | identical |

The graph removes the launch cost (about 4 ms at 256 / 3 and 5.7 ms at 64 / 0) and leaves the GPU time of the kernels, which grows with the history. The arena makes the buffers of the fused kernels static, which a graph needs; the
cuBLAS and attention calls are captured as they are. (`graph_probe.py`: the pure module alone, no Triton, captures and replays bit for bit too.)

## Caveats

* **First calls of a shape.** The first forecast of a shape runs the pure model (it builds the shape's caches), the second records, compiles and
  checks the plan (0.3 to 1.5 s with the kernels compiled; the first run on a new machine also compiles about 200 different generated kernels,
  a few minutes, and keeps them in `_generated/` and in Triton's own cache), from the third on the plan is replayed. A service can run the
  common shapes at start-up. The plans of the 256 most recently used shapes are kept.
* One request at a time per process: the plans share one arena and Triton's stream handle is a module-level variable.
* GPU only (an NVIDIA GPU with Triton); on a CPU the model is the pure PyTorch one.
* The kernels were verified on one GPU (RTX 5070, sm_120), one torch / cuBLAS / Triton version and WSL2. The replayed ATen calls are the
  pure module's own, so the bits follow the pure module on any GPU; the generated kernels use IEEE operations only, and every new shape is
  compared with the pure forward before its plan is used (a shape that differs runs without fusion, or as the pure model).
* `basin_215m_triton.py` imports `basin_215m_pytorch.py`, `tape.py`, `fuse.py` and `fuse_group.py`; a release needs all of them.
