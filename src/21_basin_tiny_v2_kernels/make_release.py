"""Build the release folder of Basin-Tiny: the weights, the configuration and the code of the one model users load.

    python make_release.py [--out results/basin_tiny_v2_release/basin-tiny]

The folder holds config.json and model.safetensors (the EMA weights of the training checkpoint), the entry point `basin_tiny.py`
(`basin_tiny_v2.py` in the repository) and the implementation files it chooses from, and a README (the model card). The weights are checked to be the checkpoint's,
tensor by tensor. The folder is what is uploaded to Hugging Face.
"""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import basin_tiny_v2  # noqa: E402

CKPT = ROOT / "results/basin_tiny_v2/best_head.pt"
CODE = (
    "basin_tiny_v2.py",
    "basin_tiny_v2_pytorch.py",
    "basin_tiny_v2_triton.py",
    "basin_tiny_v2_full.py",
    "basin_tiny_v2_graph.py",
    "tape.py",
    "fuse.py",
    "fuse_group.py",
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

# Basin-Tiny

A time-series foundation model for operational data (29.8M parameters): quantile forecasts of the next 112 steps from up to
2,048 steps of history and up to five covariates. The tiny model of the Basin family (`Basin-215M` is the medium one).

```python
import sys
sys.path.insert(0, "path/to/basin-tiny")
from basin_tiny import load_model

model = load_model("path/to/basin-tiny")         # the GPU if there is one, else the CPU
quantiles = model.forecast(context, covariates)  # (9, 112): quantiles 0.1 ... 0.9
print(model.backend)                             # the implementation it runs: "full", "graph" or "pytorch"
```

`context`: 1-D array of the history (NaN = missing). `covariates`: (K, L) array of other series on the same time axis, history only,
or None.

Requirements: `torch`, `numpy`, `safetensors`. On Linux (and WSL2) with an NVIDIA GPU, torch brings Triton and the model runs
generated Triton kernels replayed from CUDA graphs (`full`: median 4.0 ms per forecast on an RTX 5070). Without Triton (Windows)
it replays the operations of plain PyTorch from CUDA graphs (`graph`: 4.4 ms), and otherwise it runs plain PyTorch (`pytorch`:
16.6 ms on the RTX 5070, 54.1 ms on a 6-core CPU). The model runs in float32.
Every implementation gives the same forecasts, bit for bit, as plain PyTorch on the device it runs on: the matrix products are
PyTorch's own, and the kernels add only IEEE arithmetic. A check at load time makes sure (six synthetic requests against plain
PyTorch on the same device; an implementation that differs or does not run is skipped for the next one), and every new request
shape is checked again when its plan is made.
The first start on a machine compiles the GPU kernels (about 40 s more than later starts, kept on disk afterwards); the first two
requests of a history length run plain PyTorch and then build its plan and record its graph (about 0.4 s, once). See the docstring
of `basin_tiny.py`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(ROOT / "results/basin_tiny_v2_release/basin-tiny")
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
        else basin_tiny_v2.write_release(args.checkpoint, args.out)
    )
    for name in CODE:
        # in the repository the files carry "_v2" (the first Basin-Tiny's code sits in src/16_basin_tiny_kernels); in the release the
        # model is just Basin-Tiny: basin_tiny.py is its entry point
        text = (HERE / name).read_text(encoding="utf-8")
        text = text.replace("basin_tiny_v2", "basin_tiny").replace(
            "BasinTinyV2", "BasinTiny"
        )
        (out / name.replace("basin_tiny_v2", "basin_tiny")).write_bytes(
            text.encode("utf-8")
        )
    (out / "README.md").write_text(README, encoding="utf-8")
    if args.code_only:
        print(f"{out}: code files and README refreshed")
        return
    # The folder holds exactly the checkpoint's weights and configuration.
    cfg_a, state_a = basin_tiny_v2.read_weights(args.checkpoint)
    cfg_b, state_b = basin_tiny_v2.read_weights(out)
    assert basin_tiny_v2.make_config(cfg_a) == basin_tiny_v2.make_config(cfg_b)  # nosec B101
    assert state_a.keys() == state_b.keys()  # nosec B101
    for k in state_a:
        a, b = state_a[k], state_b[k]
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), k  # nosec B101
    size = sum(f.stat().st_size for f in out.iterdir()) / 2**20
    print(f"{out}: {len(state_a)} tensors identical to the checkpoint, {size:.1f} MiB")


if __name__ == "__main__":
    main()
