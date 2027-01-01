"""nMASE and nCRPS of the forecasts that `cross_gpu_check.py check --save` wrote on different machines (same cases).

    python score_cross_gpu.py A.npz [B.npz ...]

For every file and every implementation in it (research code, pytorch, triton, full): the benchmark's nMASE and nCRPS over the
cases of the file (geometric mean over the NASA datasets, relative to the naive forecast, `eval_utils_220m.summarize_nasa`), and
for pairs of files the median and the largest relative change of a case's MASE.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for sub in ("src/18_basin_220m", "src/14_nasa_benchmark", "src/05_model_training"):
    sys.path.insert(0, str(ROOT / sub))

from eval_utils_220m import summarize_nasa  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


def main():
    files = [Path(f) for f in sys.argv[1:]]
    cases, _ = load_cases(ROOT / "data/05_benchmarks/NASA_processed")
    first = np.load(files[0])
    wanted = list(first["case"])
    sel = cases.set_index("case", drop=False).loc[wanted].reset_index(drop=True)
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
    print(f"{len(sel)} cases, {sel['dataset'].nunique()} datasets")
    per_case = {}
    for f in files:
        d = np.load(f)
        label = f.parent.name or f.stem  # the machine's folder
        assert list(d["case"]) == wanted, f  # nosec B101 - a check of this tool's own data
        for key in ("fc_research", "fc_pytorch", "fc_triton", "fc_full"):
            if key not in d:
                continue
            q = d[key]
            fr = score_model(sel, q, np.zeros(len(sel)))
            rep = summarize_nasa(sel, q, naive)
            per_case[(label, key)] = fr["mase"].to_numpy()
            print(
                f"{label:12s} {key[3:]:9s} nMASE {rep['nMASE']:.5f}  nCRPS {rep['nCRPS']:.5f}"
            )
    keys = list(per_case)
    ref = next((k for k in keys if k[1] == "fc_pytorch"), None)
    for k in keys:
        if ref is None or k == ref or k[1] != "fc_pytorch":
            continue
        a, b = per_case[ref], per_case[k]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
        rel = np.abs(b[ok] - a[ok]) / a[ok]
        print(
            f"MASE of a case, {k[0]} against {ref[0]} (plain PyTorch): median change {100 * np.median(rel):.3f}%, largest {100 * rel.max():.2f}%"
        )


if __name__ == "__main__":
    main()
