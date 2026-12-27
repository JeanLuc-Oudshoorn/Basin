"""Self-contained validation scoring helpers for Basin-220M (zero dependency on legacy model_v1..v9)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from guardrails import guard
from nasa_scoring import geometric_mean, score_model


def guarded_all(
    q: np.ndarray,
    contexts: list[np.ndarray],
    *,
    reach: float = 10.0,
    hold: int | None = None,
) -> np.ndarray:
    out = np.empty_like(q)
    for i, c in enumerate(contexts):
        c_copy = np.array(c, dtype=np.float32, copy=True)
        out[i] = (
            guard(
                torch.from_numpy(np.ascontiguousarray(q[i].T))[None],
                torch.from_numpy(c_copy)[None],
                reach=reach,
                hold=hold,
            )[0]
            .numpy()
            .T
        )
    return out


def summarize_nasa(cases: pd.DataFrame, q: np.ndarray, naive_df: pd.DataFrame) -> dict:
    zero = np.zeros(len(cases))
    fr = score_model(cases, q, zero)
    groups = cases["dataset"].to_numpy()
    names = sorted(set(groups))
    per_m, per_c, per_r = {}, {}, {}
    for g in names:
        idx = np.flatnonzero(groups == g)
        mase = fr["mase"].to_numpy()[idx]
        base = naive_df["mase"].to_numpy()[idx]
        crps = fr["crps"].to_numpy()[idx]
        base_c = naive_df["crps"].to_numpy()[idx]
        ok = np.isfinite(mase) & np.isfinite(base) & (base > 0)
        mase, base, crps, base_c = mase[ok], base[ok], crps[ok], base_c[ok]
        ratio = np.maximum(mase, 1e-6) / np.maximum(base, 1e-6)
        per_m[g] = float(mase.mean() / base.mean())
        per_c[g] = float(crps.mean() / base_c.mean())
        per_r[g] = float(np.median(ratio))
    return {
        "nMASE": geometric_mean(per_m.values()),
        "nCRPS": geometric_mean(per_c.values()),
        "median_case": geometric_mean(per_r.values()),
        "per_dataset_nMASE": per_m,
        "per_dataset_nCRPS": per_c,
        "per_dataset_median": per_r,
    }
