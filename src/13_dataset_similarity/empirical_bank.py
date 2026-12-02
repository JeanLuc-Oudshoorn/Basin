"""Build the empirical parameter bank of the training generator's
`empirical_profile` pattern.

For every real table in the training half of both splits (by table and by
recording; see blind_spot_measure.py), a compact statistical description of
its outcome, in standardised units:

  period, profile      the repeating cycle (find_period) and its mean shape,
                       at most PROFILE_POINTS points
  cycle_level, cycle_size  spread of a cycle's mean and size from cycle to cycle
  slow_sd, slow_tau    the slow component: its size and decorrelation time
  ar                   AR(3) coefficients of what remains
  quantiles            the standardised innovations' quantiles (their law)
  innovation_sd        the innovations' size
  vol_persist, vol_sd  how the size of the innovations wanders (log scale AR(1))
  floor, floor_share   a floor the series rests at, and the share of time there
  levels               stored resolution: levels over the 1-99% span (0: none)
  spectrum             power of what remains after the cycle, in log-spaced
                       frequency bands (its memory at every scale)
  remainder_sd         the size of what remains after the cycle
  marginal             101 quantiles of the whole standardised series
                       (floors, skew, plateaus)
  increments           101 quantiles of its steps from one row to the next
                       (rises against falls, stillness against jumps)
  slope                its straight-line trend per row
  hold_share, hold_run the share of rows that repeat the previous reading,
                       and the mean length of such repeats (a logger
                       writing its last reading again)
  phase_quantiles      for a record with a cycle: 21 quantiles of its values
                       in each of 24 phases of the cycle (night at zero,
                       midday spread wide); NaN otherwise

The generator draws spectral surrogates: a new series with the record's
spectrum and random phases, rank-mapped onto its value distribution.

No series is stored, only these numbers; the generator draws new series from
them. The bank lives with the real tables (data/, not in git): it is derived
from licensed data and must not be published.

    python src/13_dataset_similarity/empirical_bank.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import series_features
from blind_spots import OUTPUT, ROOT, log

BANK = ROOT / "data" / "01_real_tables" / "real_v4" / "empirical_bank.npz"
PROFILE_POINTS = 256
QUANTILES = np.linspace(0.005, 0.995, 25)
SPECTRUM_BINS = np.geomspace(1 / 4096, 0.5, 65)
MARGINAL = np.linspace(0.0, 1.0, 101)
PHASES = 24
PHASE_LEVELS = np.linspace(0.0, 1.0, 21)


def _acf(x, lag):
    if len(x) <= lag + 2:
        return 0.0
    a, b = x[:-lag] - x[:-lag].mean(), x[lag:] - x[lag:].mean()
    scale = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / scale) if scale > 0 else 0.0


def describe(values):
    """The bank entry of one outcome, or None."""
    x = np.asarray(values, dtype=np.float64)[-2056:]
    finite = np.isfinite(x)
    if finite.sum() < 256:
        return None
    position = np.arange(len(x))
    recorded = x[finite]
    x = np.interp(position, position[finite], recorded)
    low, high = np.percentile(x, [1, 99])
    span = high - low
    centre, scale = float(np.median(x)), float(np.std(x))
    if not scale > 0 or not span > 0:
        return None
    # Stored resolution: the smallest gap between distinct values, if the
    # values lie on a grid of it.
    levels_found = np.unique(recorded)  # Not the values filled in for gaps.
    levels = 0.0
    # Gaps from floating-point noise (1e-15 between two copies of one
    # reading) are not steps of the grid.
    gaps = np.diff(levels_found)
    gaps = gaps[gaps > span * 1e-9]
    if len(gaps) > 1:
        ratio = gaps / gaps.min()
        if (
            span / gaps.min() <= 50_000
            and np.mean(np.abs(ratio - np.round(ratio)) < 0.05) > 0.9
        ):
            levels = float(span / gaps.min())
    z = (x - centre) / scale
    floor = float(z.min())
    floor_share = float(np.mean(z <= floor + 1e-9))
    n = len(z)
    period, strength = series_features.find_period(z) if n >= 64 else (0, 0.0)
    profile = np.zeros(1)
    cycle_level = cycle_size = 0.0
    remainder = z.copy()
    phase_quantiles = np.full((PHASES, len(PHASE_LEVELS)), np.nan)
    if period and strength >= 0.3 and n // period >= 2:
        cycles = n // period
        block = z[n - cycles * period :].reshape(cycles, period)
        profile = block.mean(axis=0)
        offsets = block.mean(axis=1) - profile.mean()
        sizes = block.std(axis=1) / max(1e-9, profile.std())
        cycle_level = float(np.std(offsets))
        cycle_size = float(np.std(np.log(np.clip(sizes, 1e-3, None))))
        phase = (np.arange(n) - (n - cycles * period)) % period
        remainder = z - profile[phase]
        bins = np.minimum(PHASES - 1, (phase / period * PHASES).astype(int))
        for b in range(PHASES):
            inside = z[bins == b]
            if len(inside) >= 2:
                phase_quantiles[b] = np.quantile(inside, PHASE_LEVELS)
        if not np.isfinite(phase_quantiles).all():
            phase_quantiles[:] = np.nan
    # The remainder's spectrum in log-spaced bands; empty bands stay NaN.
    centred = remainder - remainder.mean()
    power = np.abs(np.fft.rfft(centred)) ** 2 / n
    frequency = np.fft.rfftfreq(n)
    band = np.digitize(frequency, SPECTRUM_BINS) - 1
    spectrum = np.full(len(SPECTRUM_BINS) - 1, np.nan)
    for b in range(len(spectrum)):
        inside = (band == b) & (frequency > 0)
        if inside.any():
            spectrum[b] = power[inside].mean()
    remainder_sd = float(np.std(centred))
    marginal = np.quantile(z, MARGINAL)
    increments = np.quantile(np.diff(z), MARGINAL)
    still = np.diff(x) == 0
    hold_share = float(still.mean())
    starts = np.flatnonzero(np.diff(np.r_[0, still.astype(int)]) == 1)
    hold_run = float(still.sum() / len(starts)) if len(starts) else 0.0
    slope = float(np.polyfit(np.arange(n), z, 1)[0])
    # The slow component: a moving mean over a cycle or 32 points.
    width = int(max(period or 0, 32))
    kernel = np.ones(width) / width
    slow = np.convolve(
        np.pad(remainder, (width // 2, width - 1 - width // 2), mode="edge"),
        kernel,
        "valid",
    )
    slow_sd = float(np.std(slow))
    slow_tau = 1.0
    for lag in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        if _acf(slow, lag) < np.exp(-1):
            break
        slow_tau = float(lag)
    residual = remainder - slow
    residual = residual - residual.mean()
    # AR(3) by Yule-Walker, made stable by shrinking if needed.
    r = np.array([1.0] + [_acf(residual, k) for k in (1, 2, 3)])
    matrix = np.array([[r[abs(i - j)] for j in range(3)] for i in range(3)])
    try:
        ar = np.linalg.solve(matrix, r[1:])
    except np.linalg.LinAlgError:
        ar = np.zeros(3)
    for _ in range(60):
        if np.all(np.abs(np.roots(np.r_[1.0, -ar])) < 0.98):
            break
        ar = ar * 0.9
    else:
        ar = np.zeros(3)
    innovation = residual[3:] - (
        ar[0] * residual[2:-1] + ar[1] * residual[1:-2] + ar[2] * residual[:-3]
    )
    innovation_sd = float(np.std(innovation))
    if not innovation_sd > 0:
        innovation_sd = 1e-6
    quantiles = np.quantile(innovation / innovation_sd, QUANTILES)
    size = np.log(
        np.convolve(np.abs(innovation), np.ones(16) / 16, "same") + 1e-6 * innovation_sd
    )
    vol_persist = float(
        np.clip(_acf(size, 16) ** (1 / 16) if _acf(size, 16) > 0 else 0.0, 0, 0.995)
    )
    vol_sd = float(np.std(size - size.mean()))
    shape = np.interp(
        np.linspace(0, len(profile) - 1, min(PROFILE_POINTS, len(profile))),
        np.arange(len(profile)),
        profile,
    )
    return {
        "period": float(period if len(profile) > 1 else 0),
        "profile": shape.astype(np.float32),
        "cycle_level": cycle_level,
        "cycle_size": cycle_size,
        "slow_sd": slow_sd,
        "slow_tau": slow_tau,
        "ar": ar.astype(np.float32),
        "quantiles": quantiles.astype(np.float32),
        "innovation_sd": innovation_sd,
        "vol_persist": vol_persist,
        "vol_sd": vol_sd,
        "floor": floor,
        "floor_share": floor_share,
        "levels": levels,
        "spectrum": spectrum.astype(np.float32),
        "remainder_sd": remainder_sd,
        "marginal": marginal.astype(np.float32),
        "increments": increments.astype(np.float32),
        "slope": slope,
        "hold_share": hold_share,
        "hold_run": hold_run,
        "phase_quantiles": phase_quantiles.astype(np.float32),
    }


def describe_block(paths):
    found = []
    for path in paths:
        values = pd.read_parquet(path, columns=["outcome"])["outcome"].to_numpy()
        found.append(describe(values))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--leave-out",
        default="ett,cwru_bearing",
        help="comma-separated sources the bank never describes",
    )
    args = parser.parse_args()
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    by_table = pd.read_parquet(OUTPUT / "real" / "split_half.parquet").set_index(
        "table"
    )["split"]
    by_recording = pd.read_parquet(
        OUTPUT / "real" / "split_recording.parquet"
    ).set_index("table")["split"]
    chosen = index[
        index["table"].map(by_table).eq("train")
        & index["table"].map(by_recording).eq("train")
    ]
    # ETT and CWRU may be trained on but nothing cut from them may be
    # published; they are left out so the bank carries nothing of them.
    chosen = chosen[~chosen["source"].isin(args.leave_out.split(","))]
    paths = [ROOT / p for p in chosen["path"]]
    blocks = [paths[i : i + 100] for i in range(0, len(paths), 100)]
    with ProcessPoolExecutor(args.workers) as pool:
        entries = [e for part in pool.map(describe_block, blocks) for e in part]
    keep = [i for i, e in enumerate(entries) if e is not None]
    entries = [entries[i] for i in keep]
    sources = chosen["source"].to_numpy()[keep].astype(str)
    lengths = np.array([len(e["profile"]) for e in entries])
    profiles = np.concatenate([e["profile"] for e in entries])
    scalars = (
        "period",
        "cycle_level",
        "cycle_size",
        "slow_sd",
        "slow_tau",
        "innovation_sd",
        "vol_persist",
        "vol_sd",
        "floor",
        "floor_share",
        "levels",
        "remainder_sd",
        "slope",
        "hold_share",
        "hold_run",
    )
    BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        BANK,
        profiles=profiles,
        profile_lengths=lengths,
        ar=np.stack([e["ar"] for e in entries]),
        quantiles=np.stack([e["quantiles"] for e in entries]),
        quantile_levels=QUANTILES,
        spectrum=np.stack([e["spectrum"] for e in entries]),
        spectrum_bins=SPECTRUM_BINS,
        marginal=np.stack([e["marginal"] for e in entries]),
        increments=np.stack([e["increments"] for e in entries]),
        phase_quantiles=np.stack([e["phase_quantiles"] for e in entries]),
        phase_levels=PHASE_LEVELS,
        marginal_levels=MARGINAL,
        sources=sources,
        **{name: np.array([e[name] for e in entries]) for name in scalars},
    )
    log(f"bank: {len(entries):,} entries from {len(chosen):,} tables, {BANK}")
    log(f"by source: {pd.Series(sources).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
