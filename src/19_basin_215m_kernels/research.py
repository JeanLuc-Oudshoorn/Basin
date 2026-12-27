"""The research code of Basin-215M and the recipe whose forecasts every version of basin_215m_pytorch.py must reproduce.

The reported Basin-215M scores come from `src/18_basin_220m/eval_220m_full.py --no-up128`: the model of
`src/18_basin_220m/model_220m.py` in float32 (`use_bf16=False`, no autocast), one model call per request on the mirror
pair `[+x, -x]` (`src/15_basin_tiny/infer_v9.predict_v9_batch`, `upsample_max_len=0`), then the benchmark's history bound
(`eval_utils_220m.guarded_all`: reach 10, no hold rule). This module exposes exactly that with the same functions as the
inference module (`load_model`, `forecast_one`, `predict_batch`), so the research code can be timed and compared as one
more "module".
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
):
    sys.path.insert(0, str(ROOT / _sub))

CKPT = ROOT / "results/basin_220m/basin_215m_v9_grand/best_head.pt"


def load_model(ckpt_path=CKPT, device=None):
    from eval_220m_full import load_basin_215m

    device = torch.device("cuda" if device is None else device)
    model, _ = load_basin_215m(Path(ckpt_path), device)
    return model


def predict_batch(model, ctx_np, cov_np, device, var_mask_np=None, **_ignored):
    """(B, 1, L) history and (B, K, L) covariates (or None) -> (B, 9, 112) quantiles, no history bound."""
    from infer_v9 import predict_v9_batch

    if cov_np is None:
        cov_np = np.full_like(ctx_np, np.nan)
        if var_mask_np is None:
            var_mask_np = np.tile(np.array([[True, False]]), (ctx_np.shape[0], 1))
    return predict_v9_batch(
        model,
        ctx_np,
        cov_np,
        device,
        upsample_max_len=0,
        use_bf16=False,
        var_mask_np=var_mask_np,
    )


def forecast_one(model, device, ctx, cov):
    """One request as the reported recipe runs it: history in, (9, 112) quantiles out, bounded by the history."""
    from eval_utils_220m import guarded_all

    y = ctx[None, None, :]
    if cov is None or cov.shape[0] == 0:
        q = predict_batch(model, y, None, device, var_mask_np=np.array([[True, False]]))
    else:
        q = predict_batch(model, y, cov[None], device)
    return guarded_all(q, [ctx])[0]
