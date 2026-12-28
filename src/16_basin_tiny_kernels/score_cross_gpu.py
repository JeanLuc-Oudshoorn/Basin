"""nMASE and nCRPS of the forecasts that `cross_gpu_check.py check --save` wrote on different machines (same cases).

    python score_cross_gpu.py A.npz [B.npz ...]

For every file and both forecasts in it (research code, released model) and for each benchmark (NASA, operational): the
benchmark's nMASE and nCRPS over the 250 cases of the file (geometric mean over the datasets, relative to the naive forecast,
`eval_nasa.summarize_nasa`); for pairs of files the median and the largest relative change of a case's MASE.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for sub in ("src/15_basin_tiny", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))

from eval_nasa import summarize_nasa  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


def select(cases, ids):
    sel = cases.assign(case=cases["case"].astype(str)).set_index("case", drop=False)
    return sel.loc[list(ids)].reset_index(drop=True)


def main():
    files = [Path(f) for f in sys.argv[1:]]
    nasa, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    ops = pd.read_parquet(ROOT / "data/05_benchmarks/OPS_processed/cases.parquet")
    tables = {"nasa": nasa, "ops": ops}
    first = np.load(files[0])
    per_case = {}
    for label in ("nasa", "ops"):
        keep = first["set"] == label
        ids = first["case"][keep]
        sel = select(tables[label], ids)
        contexts = [
            np.asarray(v, dtype=np.float32)[:n]
            for v, n in zip(sel["values"], sel["context_length"])
        ]
        last = np.array([c[-1] for c in contexts])
        naive = score_model(
            sel,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(sel)),
        )
        print(f"{label}: {len(sel)} cases, {sel['dataset'].nunique()} datasets")
        for f in files:
            d = np.load(f)
            name = f.parent.name or f.stem  # the machine's folder
            assert list(d["case"][d["set"] == label]) == list(ids), f  # nosec B101 - a check of this tool's own data
            for key in ("research", "fast"):
                q = d[key][d["set"] == label]
                fr = score_model(sel, q, np.zeros(len(sel)))
                rep = summarize_nasa(sel, q, naive)
                per_case[(label, name, key)] = fr["mase"].to_numpy()
                print(
                    f"  {name:12s} {key:9s} nMASE {rep['nMASE']:.5f}  nCRPS {rep['nCRPS']:.5f}"
                )
    for label in ("nasa", "ops"):
        keys = [k for k in per_case if k[0] == label and k[2] == "research"]
        for k in keys[1:]:
            a, b = per_case[keys[0]], per_case[k]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
            rel = np.abs(b[ok] - a[ok]) / a[ok]
            print(
                f"{label}: MASE of a case, research code on {k[1]} against {keys[0][1]}: median change {100 * np.median(rel):.3f}%, largest {100 * rel.max():.2f}%"
            )


if __name__ == "__main__":
    main()
