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

(see the end of this file)

## Tried and rejected

* **Triton matrix products** (above).
* **Two CPU threads launching** (head on a side stream beside the layers): the WSL2 driver serialises the submissions (two threads need 1.78x the
  time of one for twice the launches).
* **Issuing the head's operations first or last** instead of between the layers: first +5%, last +-0.
* **Hand-written layer kernels** (RoPE and value mix, gate, SwiGLU; bit-identical, 640 of 640 calls): -3.7%; their work is done by the generated
  kernels now.
* **`addmm_` / `F.rms_norm` for the residual add and the phase normalisation**: not bit-identical (`OPTIMIZATION_LOG.md`).
