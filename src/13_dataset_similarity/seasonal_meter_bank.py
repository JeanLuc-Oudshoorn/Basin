"""Build aggregate daily meter profiles using only the training side of both splits."""

import sys

import numpy as np
import pandas as pd
from blind_spot_measure import RECORDING_SPLIT, SPLIT
from blind_spots import GENERATION, OUTPUT, ROOT

sys.path.insert(0, str(GENERATION))
from seasonal_meter import BANK

PERIODS = {"solar": 144, "electricity": 96}


def describe(values, period):
    values = np.asarray(values, dtype=float)
    days = len(values) // period
    if days < 6 or not np.isfinite(values).all():
        return None
    block = values[-days * period :].reshape(days, period)
    scale = block.std()
    if scale <= 0:
        return None
    block = (block - np.median(block)) / scale
    profile = np.median(block, axis=0)
    residual = block - profile
    edges = np.linspace(0, period, 33, dtype=int)
    centres = (edges[:-1] + edges[1:] - 1) / 2
    coefs = np.stack(
        [residual[:, a:b].mean(axis=1) for a, b in zip(edges, edges[1:])], axis=1
    )
    mean = coefs.mean(axis=0)
    _, singular, axes = np.linalg.svd(coefs - mean, full_matrices=False)
    rank = min(4, (days - 1) // 2)
    factors = np.zeros((4, 32))
    factors[:rank] = singular[:rank, None] * axes[:rank] / np.sqrt(days - 1)
    phase = np.arange(period)
    residual -= np.stack([np.interp(phase, centres, row) for row in coefs])
    profile += np.interp(phase, centres, mean)
    spread = residual.std(axis=0)
    normalized = residual / np.maximum(spread, max(1e-8, 0.05 * spread.max()))
    spectrum = np.mean(np.abs(np.fft.rfft(normalized, axis=1)) ** 2, axis=0)
    spectrum /= max(1e-8, spectrum.mean())
    gaps = np.diff(np.unique(values))
    quantum = 0.0
    if (
        len(gaps)
        and np.mean(np.abs(gaps / gaps.min() - np.rint(gaps / gaps.min())) < 0.05) > 0.9
    ):
        quantum = gaps.min() / scale
    padding = (0, max(PERIODS.values()) - period)
    return dict(
        period=period,
        profile=np.pad(profile, padding),
        factors=factors,
        spread=np.pad(spread, padding),
        spectrum=np.pad(spectrum, (0, max(PERIODS.values()) // 2 + 1 - len(spectrum))),
        bounds=[block.min(), block.max()],
        quantum=quantum,
    )


def main():
    index = pd.read_parquet(OUTPUT / "real/index.parquet")
    keep = index.source.isin(PERIODS)
    for path in (SPLIT, RECORDING_SPLIT):
        side = pd.read_parquet(path).set_index("table")["split"]
        keep &= index.table.map(side).eq("train")
    entries = []
    for row in index.loc[keep].itertuples():
        x = pd.read_parquet(ROOT / row.path, columns=["outcome"])["outcome"]
        result = describe(x, PERIODS[row.source])
        if result is not None:
            entries.append(result)
    if not entries:
        raise ValueError("No complete training days available")
    np.savez_compressed(
        BANK, **{key: np.asarray([row[key] for row in entries]) for key in entries[0]}
    )
    print(f"Built {len(entries)} daily meter summaries in {BANK}")


if __name__ == "__main__":
    main()
