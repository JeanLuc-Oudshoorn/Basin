"""Basin-Tiny, plain PyTorch operations replayed from CUDA graphs ("pytorch-graph").

The request is recorded once per input shape as one CUDA graph, as in `basin_tiny_v2_full.py`, but the graph holds the ATen operations
of the plain PyTorch model exactly as the research code issues them (cuBLAS products, PyTorch's attention, PyTorch's element-wise
kernels): no generated kernel at all. It needs nothing but PyTorch with CUDA (no Triton: Windows works too) and removes the one thing that
makes plain PyTorch slow on this model, the launch of about 900 small kernels from Python one after the other. The forecasts are bit
for bit those of the plain PyTorch model, since every kernel of the graph is the very kernel that model launches; the first replay
of every graph is compared with the eager run of the same request (a graph that differs is not used).

    model = load_model(ckpt_path, torch.device("cuda"))
    quantiles = forecast_one(model, device, ctx, cov)      # (9, 112), guarded by the history
"""

from __future__ import annotations

import atexit
import sys
import weakref
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import basin_tiny_v2_full as full  # noqa: E402
import basin_tiny_v2_pytorch as pt  # noqa: E402

BasinTinyV2Config = pt.BasinTinyV2Config
guard_np = pt.guard_np
predict_batch = full.predict_batch
forecast_one = full.forecast_one


class BasinTinyV2Graph(full.BasinTinyV2Full):
    """`BasinTinyV2Full` with the plan replayed as recorded: no element-wise fusion, no generated kernel."""

    _fuse = None


def load_model(ckpt_path, device: torch.device) -> BasinTinyV2Graph:
    model = pt.load_model(ckpt_path, device, model_class=BasinTinyV2Graph)
    if getattr(model, "_triton", False):
        atexit.register(
            lambda ref=weakref.ref(model): ref() is not None and ref().clear_graphs()
        )
    return model
