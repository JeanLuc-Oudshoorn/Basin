# Optimization log

Started 2026-12-17 21:30 (WEST), branch `perf/basin-tiny-kernel-optimization`. Machine: RTX 5070 (12 GB) in WSL2 for the
GPU, Windows 11 with 6 CPU threads for the CPU. Protocol: `bench_latency.py`, 120 real requests x 5 passes, median
over all samples; paired A/B against the previous commit where a change is judged.

## Final result (2026-12-18, commit of entry 18)

| Device | Median before -> after | Mean | p95 | Paired ratio |
|---|---|---|---|---|
| GPU (bf16) | 33.4 -> 21.3 ms | 53.2 -> 34.4 | 98.1 -> 63.3 | 0.622 |
| CPU (fp32, 6 threads) | 79.9 -> 70.9 ms | 83.4 -> 74.3 | 153.3 -> 143.1 | 0.882 |

2,746 -> 1,578 CUDA kernels per forecast (256-step history, 3 covariates). Forecasts bit-identical to the research code: 8,423 of 8,423
benchmark requests identical in all 1,609,911 internal tensors on GPU and on CPU, plus fuzz and head fuzz. The full report is
`docs/benchmark_results/BASIN_TINY_PYTORCH_LATENCY.md`.

## Baseline (verbatim copy of the research inference path)

| Device | Median | Mean | p95 | Per length (median ms) |
|---|---|---|---|---|
| GPU (bf16) | 34.24 ms | 55.04 | 102.46 | 64: 97.0, 128: 98.4, 256: 33.0, 512: 33.5, 1024: 33.2, 2048: 33.5 |

* 2,746 CUDA kernels per model call (L=256, plain mirror pair); summed kernel time 9.4 ms of about 30 ms: the model is
  launch-bound, so speed comes from fewer operations and less Python, not from faster arithmetic.
* Contexts of 128 steps or fewer take three model calls (about 3x the time).

## Changes

### 1. Time attention and feed-forward layers (kept: GPU -10.0%)

* weights cast to bf16 once (autocast re-cast ~110 of them on every call), the layer input cast once for the qkv and
  gate projections (it was cast twice), no dropout calls, no no-op casts;
* q and k normalised in one pass (one stacked weight), and rotated together: the sign of rotate-half moved into the
  sin table (`(-x) * s == x * (-s)` exactly) which also removes two `neg` per layer;
* sigmoid and `1 - alpha` of the value-residual gate computed once.
* GPU, paired A/B against the baseline commit: ratio 0.900 (per-pass 0.890 to 0.903); bit-identical on 260/260 requests and
  64/64 batched calls on GPU and CPU.

### 2. Cross-variate group attention (kept: GPU -8.4%)

* the SeriesPhase (cos, sin) is built from one stacked tensor (real part and sign-flipped imaginary part), so one product,
  one running sum and one division serve both; the two `where` with ones/zeros became one with a stacked condition and a
  constant fill; the decoder gather and the duplication of the two halves are one `index_select` and one `cat`;
* the pieces that do not depend on the layer (valid-patch mask, its running count, the stacked clock table, the gather
  index, the variate mask for attention) are built once per forward instead of once per layer;
* q and k normalised, rotated and cast together; the layer input cast once; dead branches of the research code removed.
* Found on the way: the phase computation must stay out of autocast (the research code disables it there); inside
  autocast its einsum ran in bf16 and the parity check caught it immediately.
* GPU, paired A/B against commit 1: ratio 0.916 (per pass 0.909 to 0.921); bit-identical on 260/260 requests and
  64/64 batched calls on GPU and CPU.

### 3. Attention masks as ready-made bias (kept: GPU -3.1%)

* Every attention call given a boolean mask silently launched six kernels (scalar fills, two `where`, a cast, a pad and a
  copy) before the one attention kernel. The 0 / -inf bf16 bias with a 16-byte aligned key dimension is the same bias
  PyTorch builds there; it is now built once per forward and the call is one kernel. Same numbers: 600/600 random shape
  trials bit-identical (time attention and group attention shapes) and the full parity set.
* GPU, paired A/B against commit 2: ratio 0.969 (per pass 0.962 to 0.971).
* Measured on the way (WSL2, RTX 5070): CPU cost per operation is about 6.5 to 8 us for a kernel (`cudaLaunchKernel` alone
  5.9 us), 11.6 us for a linear, 0.8 to 1.6 us for a view, and `torch.where(cond, tensor, python_scalar)` costs 14.5 us
  (it uploads the scalar) against 8 us with a tensor: scalar `where` is to be avoided. Two Python threads launching on two
  streams do not overlap their launches here (0.83x with two threads, 0.5x with three), so concurrency is not an option.

### 4. Shape-only constants cached, single-origin forward, one upload per call (kept: GPU -4.1%)

* Everything that depends only on the number of context patches is built once and cached: structural mask, rotary
  tables, the group-attention clock table, gather indices, the 0 / -inf bias template. What depends on the batch layout
  and the variate mask (role embeddings, decoder-query base, the cross-variate attention bias, `ones`) is cached per
  (rows, variates, patches, mask). The per-call time-attention bias is one `where` writing into an aligned buffer.
* The forward handles the single forecast origin the pipeline uses (views instead of `index_select` + index tensors
  uploaded from Python), returns only the 9 reported quantiles of the fused forecast (the base forecast decode, its
  `index_select` and `cummax` were computed and thrown away), picks the 9 of 41 columns before the float64 decode, and
  the final RMSNorm and the three MLPs use pre-cast weights and one input cast.
* `predict_batch` uploads `[+x, -x]` as one array (the covariates are concatenated and negated in numpy, exactly) and
  upsamples in numpy for the first upsampled call, instead of 9 small kernels and 3 uploads.
* CPU lessons (both caught by the parity check): `F.linear` fuses the bias only for a contiguous input and otherwise does
  matmul + add, which rounds differently, so a view must be made contiguous before it enters an MLP; and `sinh` on CPU
  gives last-bit different values for elements in the vectorised body and in the scalar tail of an array, so on CPU the
  decode keeps its 41-wide tensor (on GPU the 9 columns are decoded directly).
* GPU, paired A/B against commit 3: ratio 0.959 (per pass 0.956 to 0.964); bit-identical on 260/260 requests and 64/64
  batched calls on GPU and CPU.

### 5. Trend fits of the copy/trend head, batched (kept: GPU -6.1%)

* `_compute_unchoked_trends` was 407 kernels of float64 arithmetic on tensors of 2 rows. The same arithmetic now runs on
  stacked tensors: the 32 and 128 step windows together, the three trend paths together (one `asinh` chain, one
  clamp with tensor bounds), the five moment sums of the quadratic fit as two stacked products and two sums, the six
  cofactors of the 3x3 solves as one pair of gathers, one product and one subtraction (`_solve3`, 18 kernels instead of
  65), the gate comparisons as one expression, and all constants that depend only on the context length cached. About
  140 kernels.
* New tool `unit_head.py`: replays real inputs of a head function through the committed version and the working tree and
  compares every output bit for bit (266/266 calls identical here), which localises a mismatch to one function.
* GPU, paired A/B against commit 4: ratio 0.939 (per pass 0.934 to 0.941); bit-identical on 260/260 requests and 64/64
  batched calls on GPU and CPU.

### 6. Pattern lookup: pooled windows by gather, shared casts (kept: GPU -3.0%)

* `_log_windows` built the (steps+1, 160) window matrix of the history from three pooling passes (each 10 kernels, the
  16-step one twice), six pads, unfolds and two concatenations: 65 kernels. The three resolutions are pooled together
  (one `index_select`, one subtraction, one division of stacked float64 tensors), the 160 columns are one gather from the
  pooled means (positions before the first step read element 0, which is exactly zero for every resolution), and the
  window and the mask share the gather: 14 kernels. The 16-step pooling that was computed twice is shared.
* `_pattern_distances`: every matmul operand is cast to bf16 once (autocast cast key_mask five times, `own @ key_mask`
  was computed twice), and the sums that repeated (`weighted.sum`, `own.sum`, `g.square`) are shared.
* Constants that depend on the number of steps (indices, `back`, `lead_end`, masks) cached.
* GPU, paired A/B against commit 5: ratio 0.970 (per pass 0.963 to 0.974); bit-identical on 260/260 requests and 64/64
  batched calls on GPU and CPU; unit replay of `_pattern_distances` and `_prep_readout_cache` identical on 266/266 calls.

### 7. Copy/trend head: one read-out for five candidates, batched mixing (kept: GPU -5.2%; the merged read-out was reverted on GPU in 14)

* The two analog read-outs (3 univariate and 2 multivariate sharpnesses, 53 kernels each) are one read-out over 5
  candidates; the bf16 casts of its operands happen once instead of at each of the four contractions that read them.
* The coupled score rows (relative and extra) go through one batched product; the coupling matrix casts its normalised
  series once per `bmm`, skips the recent-window pass when the context is exactly 128 steps (the same numbers), and uses a
  cached mask matrix.
* The mixing stage builds the 9 candidate moves, their validity and the clamp as one tensor operation, and the weighted
  sums use one product; the five linear layers use pre-cast weights; constants of the self-check and mixing are cached;
  no clone-and-copy of the base forecast (concatenation instead).
* CPU lesson (caught by the unit replay): on CPU `exp`, `log` and `log1p` give last-bit different values for elements in
  the vectorised body and in the scalar tail of an array. Merging the two read-outs changes the array sizes and so which
  elements fall in the tail, so on CPU the head keeps two read-outs of 3 and 2 candidates, as the research code does.
* GPU, paired A/B against commit 6: ratio 0.948 (per pass 0.941 to 0.952); bit-identical on 260/260 requests and 64/64
  batched calls on GPU and CPU; unit replay of the whole head forward identical on 266/266 (GPU) and 156/156 (CPU) calls.

### 8. qkv and gate projections as one matrix product on GPU (kept: GPU -1.0%)

* Both attention layer types read the same normalised input for their qkv and gate projections; on GPU one product with
  the stacked weights (1536 x 384) replaces the two (18 kernels per forward). The results are bit-identical on GPU (260/260
  and 64/64). CPU keeps two products: the CPU matmul library may block the sum differently for another matrix width.
* GPU, paired A/B against commit 7, 12 passes: ratio 0.990 (11 of 12 passes below 1.000, range 0.984 to 1.000).
* Measured for the CPU side (3 passes, Windows, 6 threads, after commit 7): median 76.8 ms against 80.0 ms for the baseline
  (ratio 0.933); per length 64: 85.8, 128: 98.6, 256: 33.7, 512: 44.6, 1024: 64.6, 2048: 126.0 ms.

### 9. CPU: window matrix by unfold again (kept: CPU -4.0%, GPU unchanged)

* Per-stage CPU timing against the baseline showed that the gather of commit 6 (right on GPU) is far slower on CPU: the
  (steps+1, 160) window matrix took 8.0 ms instead of 0.9 ms at 2048 steps (`index_select` is a serial loop on CPU), which
  cancelled the gains of the attention layers at long contexts. The CPU path now builds the windows with padded views, unfolds
  and one concatenation as the research code does, with the shared 16-step pooling and the cached index tensors.
* A merged qkv + gate matrix product was tried on CPU as well and is bit-identical in 192 of 192 random shape trials, but one
  batched parity group differed in one value (max 6e-8), so CPU keeps two products: bit-for-bit means every shape.
* Fuzz (`fuzz.py`, random lengths 2 to 2600, 0 to 7 covariates, gaps, scales, batches, masks): 1,450 cases on GPU and 150
  on CPU identical.
* CPU (Windows, 6 threads), paired A/B against commit 8, 3 passes: ratio 0.960 (per pass 0.960 to 0.961).

### 10. Leaner statistics stage and direct layer calls (kept: GPU -1.6%)

* Patch statistics (float64): zero/one fills and the zero column of the three shifted arrays are cached constants instead
  of kernels (`zeros_like`, `ones_like` and the pads), `both_full.double()` is shared, and the unused outputs (a stacked
  three-channel view, `p_mase`, the covariate-alarm branch) are no longer computed. Tensor shapes of every `log`/`asinh`
  call are unchanged, which keeps CPU bit-identical.
* The model calls the layer `forward` methods directly: 48 `nn.Module.__call__` per forward (hook bookkeeping) are gone.
* GPU, paired A/B against commit 9, 8 passes: ratio 0.984 (per pass 0.976 to 0.990); bit-identical on GPU (260/260,
  64/64) and CPU (260/260).
* Measured and rejected: `F.rms_norm` (a fused op that would remove 5 kernels at each of 67 norms) differs from the manual
  RMSNorm chain in 19.3% of the elements; PyTorch allocator setting `expandable_segments` makes no difference; autocast
  dispatch costs under 1% (not worth rewriting every op to explicit dtypes).

### 11. Trend fits of the two windows as one batch (kept: GPU -2.2%)

* The fits of the last window and of the window before the 32-step hold-out (regressions, quadratic moment sums, the 3x3
  solve) are one function `_fit`. For 160 steps or more both windows have 128 steps and use identical weights, so the two
  sets run as one batch of twice the rows (about 45 kernels fewer); shorter contexts call it twice, as before.
* GPU, paired A/B against commit 10, 8 passes: ratio 0.978 (per pass 0.974 to 0.986); unit replay of
  `_compute_unchoked_trends` identical on 266/266 (GPU) and 156/156 (CPU) calls; parity on GPU and CPU 260/260 and 64/64.

### 12. Per-shape constant caches bounded (kept: no speed change, bounded memory)

* The caches of the per-shape constants (rotary tables, masks, gather indices, trend and window constants) grew with every
  new context length a long-running service sees. They are now bounded (48 entries per cache, oldest dropped first); a
  shape that is dropped is rebuilt on its next use.
* Forecasts unchanged: parity 260/260 and 64/64 on GPU and CPU.

### 13. Dead code of the research model removed (kept: no speed change)

* The single file kept the whole research model definition although the released checkpoint uses one configuration: causal
  convolution stem, sink token, last-patch skip, self-bias, calm and alarm gates, encoder-only group attention and the
  weight initialisation were never executed. They are removed (100 lines) and `BasinTinyConfig.check_supported()` raises
  `NotImplementedError` for a configuration this file does not implement, instead of silently computing something else.
  The module order is now configuration, layers, copy/trend head, model, pipeline.
* Forecasts unchanged: parity 260/260 and 64/64 on GPU and CPU, fuzz 600/600 (GPU, seed 21) and edge cases identical
  (GPU).

### 14. Correction: the GPU read-out is two calls again (found by the full comparison of 8,043 benchmark forecasts)

* `full_eval.py` (every NASA case and every validation case, research code against module, bit for bit) found one validation
  forecast of 3,058 that differed (case 932: 128 steps, one covariate; 89 of 1,008 values, largest difference 2.8e-6, which is
  1.3e-5 of the series' standard deviation). NASA was 4,985 of 4,985. All 260 parity requests, 2,050 fuzz requests and 64 batched
  calls had passed before, so the end-to-end checks were blind to it.
* Bisected over the commits: first wrong in 7 (merged read-out), and only in `forward` of the copy/trend head; every other
  head function was identical. Replaying the captured inputs of that case through the read-out showed which values differ:
  the two float32 sums over the pattern positions (`mean_score = (wt * scored).sum(-1)` and the entropy sum behind `n_eff`),
  17 of 70 and 24 of 70 values at the last bit, while the matrix products and the softmax were identical.
* Cause: PyTorch's CUDA sum over a trailing dimension longer than 128 values reads the row with vectorised loads and an
  alignment prologue, so the order of the additions depends on where the row starts in memory. A row of s = steps + 1 values
  (odd for an even context) starts at a different offset when three candidates and two candidates are stacked into five, so
  the same row is added in another order and the last bit changes. Row length, row count and layout of every reduction over
  more than 128 values therefore have to stay exactly as in the research code. (On CPU the same read-out already had to stay
  in two calls, for the `exp`/`log` tail effect.)
* Fix: both devices run the read-out as two calls (3 and 2 candidates) with the research code's shapes. The saved case, all
  260 parity requests, 400 fuzz requests and the edge cases are identical again.
* New tool `deep_parity.py`: compares the internal tensors of the research code and the module (all 12 blocks, their time
  attention / group attention / feed-forward outputs, the patch features, embeddings, the head's inputs and every head
  function) instead of only the final forecast; a last-bit difference inside the model usually does not reach the forecast,
  which is why the earlier checks passed. It flags the old merged read-out on the saved case (`readout:calls`, `head_out`).
  `unit_head.py --case` replays a saved case through any two revisions.

### 15. Casts fused into the producing operation, shared read-out work, one stray copy (kept: GPU -3.9%)

* A bf16 cast that directly follows a float32 product is free: `torch.mul(a, b, out=empty_like(a, dtype=bf16))` forms the
  product in float32 and rounds to bf16 on the store, the same rounding as `(a * b).to(bf16)`, in one kernel instead of two
  (checked on random data and on inf, nan, denormals, huge values: identical for `mul`, `div`, `sub`, `add`, `sigmoid`;
  `clamp`, `clamp_max` and `abs` do not accept another output dtype). Used at the 30 RMSNorm outputs of the layers (the
  weight multiply writes the bf16 input of the next matrix product), the 18 q/k norms, the rotation sum of the group
  attention, and the squared / doubled / normalised operands of the pattern lookup, the self-check and the coupling matrix.
  GPU only: on CPU the cast is a no-op and the plain product is used.
* The time attention's rotated and unrotated halves of q and k are written to the bf16 tensor by two multiplies that also
  apply the length scale (q: the scale, k: exactly 1.0): it replaces concatenate, in-place scale and cast.
* The two read-out calls share what does not depend on the candidates (validity, masks, the moved windows and their casts).
* `ri[0] += 1.0` on a view in the group attention's phase computation made a copy of the tensor onto itself on every layer
  (a kernel); `ri[0].add_(1.0)` does not.
* CUDA kernels per forecast (L = 256, 3 covariates, from `kernel_inventory.py`): 1,685 -> 1,589.
* GPU, paired A/B against the previous commit, 8 passes: ratio 0.961 (per pass 0.959 to 0.965); parity 260/260 and 64/64
  (GPU and CPU), deep parity 8,423 of 8,423 requests with the previous commit and 880 requests (fuzz, validation, parity;
  GPU and CPU) with this one.
* Measured and not kept: writing the gate product straight into the transposed layout (the attention kernel already
  returns that layout; the `contiguous()` it replaced was never a copy); pinned staging memory for the upload and download
  (about 20 us of a 140 us round trip); putting the sign of the rotate-half into a table in the group attention (no
  operation saved).

### 16. Two more shape-dependent merges undone (found by batched deep parity); head fuzz

* `deep_parity.py --set fuzzbatch` (batches of 2 to 8 requests, up to 2,600 steps, up to 5 covariates, variate masks) found
  two internal differences that never reached the forecast, both in batched calls:
  1. the two coupled score rows were one `bmm` of batch 2B instead of two of batch B; for some batch sizes the bf16 result
     differs in a few values (4 of 32,020 in the case found). Back to two products of batch B.
  2. the running sums of the pattern lookup were one `cumsum` of a stacked (2, rows, steps) tensor instead of two of
     (rows, steps); for large inputs (16 rows x 1,280 steps and up) the scan adds in another order, and with data of a wide
     dynamic range 0.04% of the window values changed (5,472 of 13.3M in the case found). Back to two scans, stacked
     afterwards.
* Both are the same family as entry 14: a reduction, scan or matrix product whose tensor shape, batch or memory layout is not
  the research code's can change the order of additions. The rule is now explicit: elementwise operations can be merged
  freely; sums, scans, softmax and matrix products keep the research code's shapes.
* New tool `head_fuzz.py`: random inputs (1 to 20 rows, 1 to 8 variates, 32 to 2,048 steps, gaps, masks, and half of them
  built in the head's own asinh space with values from 1e-9 to 10, which is what makes float sums order-sensitive) go
  through the research head and the module's head, and every head function is compared. It flags the old version of
  this entry's two defects in 17% of its calls (84 of 500) and passes 5,000 calls on GPU and 800 on CPU after the fix;
  the whole-model fuzz had needed 600 batches to find one of them.
* Verification after the fix: parity 260/260 and 64/64 (GPU, CPU); batched deep parity 1,700 batches identical
  (GPU, seeds 5 to 9); head fuzz 5,000 (GPU) and 800 (CPU) identical.

### 17. alpha * v_first of all layers in one kernel, validity mask folded into the clock table (kept: GPU -0.2%)

* The value-residual mix of layers 1 to 11 needs `alpha_l * v_first` (bf16 products, rounded one by one); `v_first` is the same for
  all of them, so one broadcast product `alpha_all * v_first` (11 layers at once, same rounding) replaces 11 products.
* In the group attention's phase computation `(u * m) * cs` became `u * (cs * m)` with `cs * m` built once per forward: for a 0/1
  mask the two are identical, including the sign of zeros and NaN/inf in `u` (checked by hand and by deep parity).
* 15 kernels fewer (1,593 -> 1,578 per forecast). GPU paired A/B against the previous commit: ratio 0.998 over 20 passes
  (per pass 0.991 to 1.011): a gain of a few tenths of a percent, kept because it is consistent and costs two lines.
  Parity 260/260 and 64/64 (GPU, CPU), deep parity 850 requests (parity set, fuzz, batched fuzz; GPU and CPU) identical.

### 18. Page-locked staging for the transfers, the final guard in numpy (kept: GPU -0.3% to -0.7%)

* An upload from ordinary (pageable) memory blocks the CPU for about 150 us in WSL2 (the driver copies through a staging
  buffer and waits); an upload from page-locked memory returns after about 9 us and the copy overlaps with the launches that
  follow. The `[+x, -x]` array is now written straight into a reusable page-locked buffer (one growing buffer per transfer
  slot) and uploaded with `non_blocking=True`; the result comes back through a page-locked buffer too. Reuse is safe because
  every forecast ends with a synchronising download. (A round-trip test that forced the synchronisation had shown only 20 us:
  the saving is the blocking time of the upload, which only shows in the real pipeline.)
* `guard_np` (the history bound, reach 4, no hold rule) does the same float32 operations in numpy instead of 20 tiny CPU
  tensor operations (66 us -> about 15 us). Checked against the tensor `guard` on 20,000 random and extreme histories and
  forecasts (constant, all NaN, +-inf, +-3.4e38, one-sided, NaN in the forecast): identical in values and bit patterns.
* GPU, paired A/B against the previous commit, 12 passes each in two runs: ratio 0.993 and 0.997. Parity 260/260 and 64/64
  (GPU, CPU), edge cases identical, fuzz 300/300, deep parity 100/100.
