"""Build the release folder of Basin-Tiny: the weights, the configuration and the code of the one model users load.

    python make_release.py [--out results/basin_tiny_release/basin-tiny]

The folder holds config.json and model.safetensors (the EMA weights of the training checkpoint), the entry point `basin_tiny.py`
and the three implementation files it chooses from, and a README. The weights are checked to be the checkpoint's, tensor by tensor.
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import basin_tiny  # noqa: E402

CKPT = ROOT / "results/basin_next/bn_v13_v11a_safeq_head/champion_v13_v11a_safeq.pt"
CODE = (
    "basin_tiny.py",
    "basin_tiny_pytorch.py",
    "basin_tiny_triton.py",
    "basin_tiny_full.py",
    "cpu_split.py",
)

README = """# Basin-Tiny

A time-series foundation model for operational data (29.6M parameters): quantile forecasts of the next 112 steps from up to
2,048 steps of history and up to five covariates.

```python
import sys
sys.path.insert(0, "path/to/basin-tiny")
from basin_tiny import load_model

model = load_model("path/to/basin-tiny")         # the GPU if there is one, else the CPU
quantiles = model.forecast(context, covariates)  # (9, 112): quantiles 0.1 ... 0.9
print(model.backend)                             # the implementation it runs: "full", "triton", "pytorch" or (CPU) "pytorch-split"
```

`context`: 1-D array of the history (NaN = missing). `covariates`: (K, L) array of other series on the same time axis, history only,
or None.

Requirements: `torch`, `numpy`, `safetensors`. On Linux (and WSL2) with an NVIDIA GPU, torch brings Triton and the model runs its
Triton kernels replayed from CUDA graphs (median 1.3 ms per forecast on an RTX 5070); elsewhere it runs plain PyTorch (about 22 ms
on the same GPU). All implementations give the same forecasts as plain PyTorch on the same device, bit for bit, on every GPU
and on the CPU; there is no tolerance. The kernels were written on an RTX 5070, and another GPU type rounds differently (plain
PyTorch included), so a check of every new request shape finds out whether the kernels still give plain PyTorch's bits on your
GPU; a shape for which they do not runs plain PyTorch recorded as a CUDA graph (`model.shape_modes` counts the shapes of each
kind), about 2 to 4 times slower than the kernels. A check at load time makes sure as well.
The first start on a machine compiles the GPU kernels, and the first request of every history length records its graph.
On a CPU the histories of 1,024 steps or more run with their large matrix products on two thread teams (`pytorch-split`, same bits;
`BASIN_CPU_SPLIT=0` turns it off). See the docstring of `basin_tiny.py`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out", default=str(ROOT / "results/basin_tiny_release/basin-tiny")
    )
    ap.add_argument("--checkpoint", default=str(CKPT))
    args = ap.parse_args()
    out = basin_tiny.write_release(args.checkpoint, args.out)
    for name in CODE:
        shutil.copy2(HERE / name, out / name)
    (out / "README.md").write_text(README, encoding="utf-8")
    # The folder holds exactly the checkpoint's weights and configuration.
    cfg_a, state_a = basin_tiny.read_weights(args.checkpoint)
    cfg_b, state_b = basin_tiny.read_weights(out)
    assert basin_tiny.make_config(cfg_a) == basin_tiny.make_config(cfg_b)  # nosec B101
    assert state_a.keys() == state_b.keys()  # nosec B101
    for k in state_a:
        a, b = state_a[k], state_b[k]
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), k  # nosec B101
    size = sum(f.stat().st_size for f in out.iterdir()) / 2**20
    print(f"{out}: {len(state_a)} tensors identical to the checkpoint, {size:.1f} MiB")


if __name__ == "__main__":
    main()
