# Basin-Tiny inference code (stage 21)

Inference code for Basin-Tiny (`best_head.pt` of `basin_tiny_v2_1_polish`, 29.8M parameters), optimized for forecast latency without
changing a single forecast value. Basin-Tiny has the architecture of Basin-215M (`src/18_basin_220m/model_220m.py`, the pipeline of
`src/15_basin_tiny/infer_v9.py`, the benchmark's history bound of `eval_utils_220m.py`) with 12 layers, `d_model = 384`, 6 heads and
`d_ff = 992`, so this folder is the code of stage 19 (`src/19_basin_215m_kernels`) with the four sizes changed, one more implementation
level (`graph`) and no CPU split. The first Basin-Tiny (29.6M, a different architecture) has its code in `src/16_basin_tiny_kernels`. `mkl_order/` holds the
probes of the CPU matrix products (MKL's summation order, a kernel of our own, a two-team split) described in section 8 of `FULL_LOG.md`.

* **`basin_tiny_v2_pytorch.py`: plain eager PyTorch, CPU or GPU.**
* **`basin_tiny_v2_triton.py`: the same forecasts with generated Triton kernels** for the element-wise work, launched one by one
  (needs `tape.py`, `fuse.py`, `fuse_group.py`).
* **`basin_tiny_v2_graph.py`: the operations of plain PyTorch, replayed from CUDA graphs**, one graph per request shape. No generated
  kernel, no Triton: only PyTorch with CUDA.
* **`basin_tiny_v2_full.py`: the Triton version replayed from CUDA graphs** (the graph classes also put the head's history-only
  kernels on a second stream, `tape.build(branch="head")`).
* **`basin_tiny_v2.py`: the entry point**: `load_model(path)` takes a release folder (`config.json` + `model.safetensors`) or the `.pt`
  checkpoint, tries `full`, `graph`, `pytorch` on a GPU (`pytorch` on a CPU), checks each against plain PyTorch on the same device at load
  time and returns the first that passes. `make_release.py` builds the folder that is published (the files get their names without `_v2`:
  `basin_tiny.py` is the entry point there).

```python
import sys

sys.path.insert(0, "path/to/basin-tiny")  # the release folder
from basin_tiny import load_model

model = load_model("path/to/basin-tiny")  # the GPU if there is one, else the CPU
print(model.backend)  # "full", "graph" or "pytorch"
quantiles = model.forecast(
    context, covariates
)  # (9, 112): quantiles 0.1 ... 0.9 of the next 112 steps
```

`context` is a float32 vector (NaN = missing); `covariates` is a float32 array of shape (K, L) on the same time axis, or `None`.

## Results

NASA protocol (all 4,985 cases, one call each, history in and quantiles out, batch size 1), RTX 5070 and Ryzen 5 7600X3D (6 threads)
under WSL2, float32, nothing else of ours running; final session 2027-01-01 23:28 to 23:48. Every forecast of every implementation is the one of the research code
in every raw bit (all 13,306 cases of the NASA, operational and `val_add_v5` benchmarks).

| Implementation | Median (mean, p95) in ms | Fastest peer in the same session |
|---|---:|---:|
| GPU `full`: Triton kernels from CUDA graphs | 3.98 (4.9, 11.7) | Simons-25M, eager: 12.8 ms (3.2x) |
| GPU `graph`: plain PyTorch operations from CUDA graphs | 4.44 (5.4, 12.5) | (2.9x) |
| GPU `pytorch`: eager PyTorch | 16.6 (16.6, 18.2) | (0.8x) |
| CPU `pytorch`: plain PyTorch, 6 threads | 54.1 (82.9, 266) | Simons-25M: 44.2 ms (0.8x) |

See `FULL_LOG.md` for the by-length numbers, what was tried (the order in which MKL adds the products and a kernel of our own, more threads,
a second stream in the graphs) and why a forecast cannot be ten times faster than the fastest published model of its size on these machines
without changing its bits. `mkl_order/` holds the probes of the CPU products.

## Checks (run from the repository root; GPU ones in WSL2 / Linux)

```
python src/21_basin_tiny_v2_kernels/make_oracle.py --device cuda        # the research code's forecasts of the parity requests
python src/21_basin_tiny_v2_kernels/parity.py --device cuda --batched --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py
python src/21_basin_tiny_v2_kernels/edge_cases.py --device cuda --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py
python src/21_basin_tiny_v2_kernels/fuzz.py --device cuda --n 150 --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py
python src/21_basin_tiny_v2_kernels/full_eval.py --device cuda --repeat 3 --module src/21_basin_tiny_v2_kernels/basin_tiny_v2.py
python src/21_basin_tiny_v2_kernels/stress_branch.py 1500 basin_tiny_v2_full    # thousands of graph replays, bits against plain PyTorch
python src/21_basin_tiny_v2_kernels/interleave_check.py                          # forced interleavings of the two streams in the graphs
python src/21_basin_tiny_v2_kernels/fail_path_check.py                           # a failing plan: the fallback keeps the bits
python src/21_basin_tiny_v2_kernels/load_model_check.py --entry basin_tiny_v2 --release results/basin_tiny_v2_release/basin-tiny   # load_model() as a user calls it (add --device cpu; --code-dir DIR for a release folder alone)
python src/21_basin_tiny_v2_kernels/cross_gpu_check.py check --release results/basin_tiny_v2_release/basin-tiny   # on another GPU (RTX 4090 and 5090 on RunPod, 2027-01-02: 250/250 identical)
bash src/20_latency_study/run_all.sh --only basin_tiny_v2               # the latency study of the model
```

`full_eval.py` forecasts every case of the NASA benchmark (4,985), the operational benchmark (4,330) and `val_add_v5` (3,991) with the
research code and the module, compares the raw bits and prints both nMASE / nCRPS. On the CPU add `--device cpu --threads 6`.
