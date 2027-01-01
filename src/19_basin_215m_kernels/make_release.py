"""Build the release folder of Basin-215M: the weights, the configuration and the code of the one model users load.

    python make_release.py [--out results/basin_215m_release/basin-215m]

The folder holds config.json and model.safetensors (the EMA weights of the training checkpoint), the entry point `basin_215m.py`
and the implementation files it chooses from, and a README (the model card). The weights are checked to be the checkpoint's,
tensor by tensor. The folder is what is uploaded to Hugging Face.
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import basin_215m  # noqa: E402

CKPT = ROOT / "results/basin_220m/basin_215m_v9_grand/best_head.pt"
CODE = (
    "basin_215m.py",
    "basin_215m_pytorch.py",
    "basin_215m_triton.py",
    "basin_215m_full.py",
    "tape.py",
    "fuse.py",
    "fuse_group.py",
    "cpu_split.py",
)

README = """---
pipeline_tag: time-series-forecasting
tags:
  - time-series
  - forecasting
  - probabilistic-forecasting
  - foundation-model
  - pytorch
# license: (to be set by the repository owner before the upload)
---

# Basin-215M

A time-series foundation model for operational data (214.7M parameters): quantile forecasts of the next 112 steps from up to
2,048 steps of history and up to five covariates. The medium model of the Basin family.

```python
import sys
sys.path.insert(0, "path/to/basin-215m")
from basin_215m import load_model

model = load_model("path/to/basin-215m")         # the GPU if there is one, else the CPU
quantiles = model.forecast(context, covariates)  # (9, 112): quantiles 0.1 ... 0.9
print(model.backend)                             # the implementation it runs: "full", "triton", "pytorch" or (CPU) "pytorch-split"
```

`context`: 1-D array of the history (NaN = missing). `covariates`: (K, L) array of other series on the same time axis, history only,
or None.

Requirements: `torch`, `numpy`, `safetensors`. On Linux (and WSL2) with an NVIDIA GPU, torch brings Triton and the model runs
generated Triton kernels replayed from CUDA graphs (median 13.0 ms per forecast on an RTX 5070, 5.7 ms on an RTX 4090,
6.2 ms on an RTX 5090); elsewhere it runs plain PyTorch (22.5 ms on the RTX 5070; on a 6-core CPU 213 ms, with its large matrix products on two thread teams: `pytorch-split`, same bits, 272 ms without; `BASIN_CPU_SPLIT=0` turns it off).
All three implementations give the same forecasts, bit for bit, as plain PyTorch on the device they run on: the matrix products
are PyTorch's own, and the kernels add only IEEE arithmetic. A check at load time makes sure (six synthetic requests against plain
PyTorch on the same device; an implementation that differs or does not run is skipped for the next one), and every new request
shape is checked again when its plan is made.
The first start on a machine compiles the GPU kernels (25 to 70 s, kept on disk afterwards); the first two requests of a history
length run plain PyTorch and then build its plan and record its graph (about 0.4 s, once). See the docstring of `basin_215m.py`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(ROOT / "results/basin_215m_release/basin-215m")
    )
    ap.add_argument("--checkpoint", default=str(CKPT))
    ap.add_argument(
        "--code-only",
        action="store_true",
        help="refresh the code files and the README of an existing folder (the weights stay)",
    )
    args = ap.parse_args()
    out = (
        Path(args.out)
        if args.code_only
        else basin_215m.write_release(args.checkpoint, args.out)
    )
    for name in CODE:
        shutil.copy2(HERE / name, out / name)
    (out / "README.md").write_text(README, encoding="utf-8")
    if args.code_only:
        print(f"{out}: code files and README refreshed")
        return
    # The folder holds exactly the checkpoint's weights and configuration.
    cfg_a, state_a = basin_215m.read_weights(args.checkpoint)
    cfg_b, state_b = basin_215m.read_weights(out)
    assert basin_215m.make_config(cfg_a) == basin_215m.make_config(cfg_b)  # nosec B101
    assert state_a.keys() == state_b.keys()  # nosec B101
    for k in state_a:
        a, b = state_a[k], state_b[k]
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), k  # nosec B101
    size = sum(f.stat().st_size for f in out.iterdir()) / 2**20
    print(f"{out}: {len(state_a)} tensors identical to the checkpoint, {size:.1f} MiB")


if __name__ == "__main__":
    main()
