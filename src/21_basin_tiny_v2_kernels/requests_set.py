"""Fixed request sets for checking and timing the Basin-Tiny inference code (the same requests as for Basin-Tiny).

`parity`: ~350 requests that cover the code paths of the forecast pipeline (real NASA and validation cases over every
          context length and covariate count, plus synthetic edge cases: gaps, constants, huge and tiny scales,
          ramps, odd lengths, many variates, masked variates).
`bench` : 120 real requests, 20 per context length (64 ... 2048), covariate counts 0 to 5 mixed in (the protocol of
          the old portable-model latency table: one table at one origin, history in, forecast out).

A request is (name, ctx (L,) float32 with NaN = missing, cov (K, L) float32 or None). Sets are cached as .npz under
results/basin_tiny_kernels/ so that later runs do not depend on the benchmark data folders.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "results" / "basin_tiny_v2_kernels"


def _real_pool():
    import pandas as pd

    sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
    from nasa_cases import load_cases

    nasa, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    val4 = pd.read_parquet(ROOT / "data/05_benchmarks/val_add_v4/cases.parquet")
    pool = []
    for tag, df in (("nasa", nasa), ("val4", val4)):
        lengths = df["context_length"].to_numpy()
        counts = df["covariates"].apply(len).to_numpy()
        values = df["values"].to_numpy()
        covs = df["covariate_values"].to_numpy()
        for i in range(len(df)):
            n, k = int(lengths[i]), int(counts[i])
            ctx = np.asarray(values[i][:n], dtype=np.float32)
            cov = np.asarray(covs[i], dtype=np.float32).reshape(k, n) if k else None
            pool.append((f"{tag}:{int(df['case'].iloc[i])}", n, k, ctx, cov))
    return pool


def _pick(pool, per_cell: int, rng, lengths, counts):
    cells: dict[tuple[int, int], list] = {}
    for item in pool:
        cells.setdefault((item[1], item[2]), []).append(item)
    out = []
    for n in lengths:
        for k in counts:
            items = cells.get((n, k), [])
            if not items:
                continue
            take = rng.choice(len(items), size=min(per_cell, len(items)), replace=False)
            out += [items[j] for j in sorted(take)]
    return out


def _synthetic(rng):
    """Edge cases. Each is (name, ctx, cov) with covariates possibly containing NaN (a masked variate)."""
    out = []

    def wave(n, period=24.0, noise=0.1):
        t = np.arange(n, dtype=np.float64)
        return (np.sin(2 * np.pi * t / period) + noise * rng.standard_normal(n)).astype(
            np.float32
        )

    for n in (
        8,
        24,
        63,
        64,
        65,
        100,
        127,
        128,
        129,
        191,
        200,
        255,
        256,
        333,
        500,
        1000,
        1500,
        2047,
        2048,
        2500,
    ):
        for k in (0, 1, 3):
            ctx = wave(n)
            cov = (
                np.stack([wave(n, 17.0 + j) for j in range(k)]).astype(np.float32)
                if k
                else None
            )
            out.append((f"syn:wave_L{n}_K{k}", ctx, cov))
    for n in (64, 128, 300, 1024):
        base = wave(n)
        out.append(
            (f"syn:const_L{n}", np.full(n, 3.25, np.float32), np.stack([wave(n)]))
        )
        out.append((f"syn:zeros_L{n}", np.zeros(n, np.float32), None))
        out.append(
            (
                f"syn:ramp_L{n}",
                np.linspace(0, 50, n, dtype=np.float32)
                + 0.01 * rng.standard_normal(n).astype(np.float32),
                np.stack([wave(n)]),
            )
        )
        out.append(
            (
                f"syn:quad_L{n}",
                (
                    np.linspace(-1, 1, n) ** 2 * 40 + 0.05 * rng.standard_normal(n)
                ).astype(np.float32),
                None,
            )
        )
        out.append((f"syn:huge_L{n}", base * 3.0e7 + 5.0e8, np.stack([wave(n) * 1e5])))
        out.append(
            (f"syn:tiny_L{n}", base * 4.0e-9 + 1.0e-8, np.stack([wave(n) * 1e-12]))
        )
        gappy = base.copy()
        gappy[rng.random(n) < 0.2] = np.nan
        out.append((f"syn:gaps_L{n}", gappy, np.stack([gappy.copy(), wave(n)])))
        lead = base.copy()
        lead[: n // 3] = np.nan
        out.append((f"syn:leadnan_L{n}", lead, np.stack([wave(n)])))
        step = np.where(np.arange(n) < n // 2, 1.0, 4.0).astype(
            np.float32
        ) + 0.02 * rng.standard_normal(n).astype(np.float32)
        out.append((f"syn:step_L{n}", step, np.stack([step * 0.5, wave(n)])))
        spike = base.copy()
        spike[n // 2] += 80.0
        out.append((f"syn:spike_L{n}", spike, None))
        out.append(
            (
                f"syn:noise_L{n}",
                rng.standard_normal(n).astype(np.float32),
                np.stack([rng.standard_normal(n).astype(np.float32)]),
            )
        )
        out.append((f"syn:nancov_L{n}", base, np.full((2, n), np.nan, np.float32)))
        out.append(
            (
                f"syn:manyvars_L{n}",
                base,
                np.stack([wave(n, 11.0 + j) for j in range(7)]).astype(np.float32),
            )
        )
        out.append(
            (
                f"syn:flat_tail_L{n}",
                np.concatenate([base[: n - 40], np.full(40, base[n - 41])]).astype(
                    np.float32
                ),
                np.stack([wave(n)]),
            )
        )
        out.append(
            (f"syn:int_steps_L{n}", np.round(base * 3.0).astype(np.float32), None)
        )
    return out


def build(kind: str, seed: int = 20261217):
    rng = np.random.default_rng(seed)
    pool = _real_pool()
    lengths = (64, 128, 256, 512, 1024, 2048)
    if kind == "parity":
        reqs = [
            (name, ctx, cov)
            for name, _, _, ctx, cov in _pick(pool, 4, rng, lengths, range(0, 6))
        ]
        reqs += _synthetic(rng)
    elif kind == "bench":
        reqs = []
        for n in lengths:
            sub = [p for p in pool if p[1] == n]
            for j in range(20):
                k = j % 6
                cand = [p for p in sub if p[2] == k]
                if not cand:
                    cand = sub
                p = cand[int(rng.integers(len(cand)))]
                reqs.append((p[0], p[3], p[4]))
    else:
        raise ValueError(kind)
    return reqs


def save(path: Path, reqs):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([r[0] for r in reqs])
    ctx_len = np.array([len(r[1]) for r in reqs], dtype=np.int64)
    cov_k = np.array(
        [0 if r[2] is None else r[2].shape[0] for r in reqs], dtype=np.int64
    )
    ctx_flat = np.concatenate([np.asarray(r[1], np.float32) for r in reqs])
    cov_flat = np.concatenate(
        [np.asarray(r[2], np.float32).reshape(-1) for r in reqs if r[2] is not None]
        or [np.zeros(0, np.float32)]
    )
    np.savez(
        path,
        names=names,
        ctx_len=ctx_len,
        cov_k=cov_k,
        ctx_flat=ctx_flat,
        cov_flat=cov_flat,
    )


def load(kind: str):
    path = CACHE / f"requests_{kind}.npz"
    if not path.exists():
        save(path, build(kind))
    z = np.load(path)
    reqs, c0, v0 = [], 0, 0
    for name, n, k in zip(z["names"], z["ctx_len"], z["cov_k"]):
        n, k = int(n), int(k)
        ctx = z["ctx_flat"][c0 : c0 + n].copy()
        c0 += n
        cov = None
        if k:
            cov = z["cov_flat"][v0 : v0 + k * n].reshape(k, n).copy()
            v0 += k * n
        reqs.append((str(name), ctx, cov))
    return reqs


if __name__ == "__main__":
    for kind in ("parity", "bench"):
        r = load(kind)
        lens = np.array([len(x[1]) for x in r])
        ks = np.array([0 if x[2] is None else x[2].shape[0] for x in r])
        print(
            kind,
            len(r),
            "requests; lengths",
            dict(zip(*np.unique(lens, return_counts=True))),
            "K",
            dict(zip(*np.unique(ks, return_counts=True))),
        )
