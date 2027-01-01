"""Markdown tables of the latency study from the JSON files in results/latency_study/.

python report_tables.py readme     # the README benchmark table: models sorted by NASA nMASE, CPU | GPU plain | GPU custom
python report_tables.py all        # every configuration that was run, with median, mean and 95th percentile
python report_tables.py lengths    # median per history length of the GPU configurations
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/latency_study"

# key, README label, group, NASA nMASE, operational nMASE, best of its group on NASA, on the operational benchmark.
# The accuracy columns are those of the benchmark reports (docs/benchmark_results); they are not measured here.
ROWS = [
    ("basin_215m", "**Basin-215M** (214.7M)", "Medium", "0.713", "0.542", True, True),
    ("chronos3_base", "Chronos-3-base (473M)", "Large", "0.726", "0.555", True, True),
    ("basin_tiny_v2", "**Basin-Tiny** (29.8M)", "Tiny", "0.726", "0.555", True, True),
    # the first Basin-Tiny (29.6M, superseded): measured on 2026-12-28, kept in the full listing, not in the README table
    (
        "basin_tiny",
        "Basin-Tiny, previous version (29.6M)",
        "Tiny",
        "0.745",
        "0.557",
        False,
        False,
    ),
    (
        "chronos3_small",
        "Chronos-3-small (156M)",
        "Medium",
        "0.732",
        "0.563",
        False,
        False,
    ),
    (
        "timestral_209m",
        "Timestral-209M (209M)",
        "Medium",
        "0.738",
        "0.549",
        False,
        False,
    ),
    ("timestral_28m", "Timestral-28M (28M)", "Tiny", "0.760", "0.576", False, False),
    ("chronos3_tiny", "Chronos-3 tiny (25M)", "Tiny", "0.764", "0.586", False, False),
    ("simons_178m", "Simons-178M (178M)", "Medium", "0.767", "0.574", False, False),
    ("tsfm1_224m", "TSFM-1-224M (224M)", "Medium", "0.770", "0.570", False, False),
    ("simons_297m", "Simons-297M (297M)", "Large", "0.771", "0.580", False, False),
    ("timeh2o_v1", "TimeH2O-v1 (108.8M)", "Medium", "0.773", "0.561", False, False),
    ("tsfm1_28m", "TSFM-1-28M (26.9M)", "Tiny", "0.775", "0.577", False, False),
    ("simons_25m", "Simons-25M (25.1M)", "Tiny", "0.779", "0.592", False, False),
    ("holtwinters", "Holt-Winters", "Classical", "1.029", "0.919", True, False),
    ("autotheta", "AutoTheta", "Classical", "1.052", "0.882", False, True),
]
DASH = "–"


def load():
    data = {}
    for path in sorted(OUT.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        data[d["id"]] = d
    return data


def ms(v, digits=None):
    if v is None:
        return DASH
    if v >= 1000:
        return f"{v / 1000:.1f} s"
    if v >= 100:
        return f"{v:.0f} ms"
    return f"{v:.1f} ms" if digits is None else f"{v:.{digits}f} ms"


def column(data, key):
    def median(device, name):
        d = data.get(f"{key}__{device}_{name}")
        return None if d is None else d["median_ms"]

    # The CPU column is what the package does by itself on this CPU. For the Basin models that can be the `split` implementation that
    # `load_model` picks (large products on two thread teams); it is shown where it moves the median by more than 5%, the drift
    # between runs of this machine (Basin-215M), and the plain number where it does not (Basin-Tiny).
    cpu = median("cpu", "plain")
    split = median("cpu", "split")
    if split is not None and (cpu is None or split < 0.95 * cpu):
        cpu = split
    return cpu, median("gpu", "plain"), median("gpu", "custom")


NOT_IN_README = {"basin_tiny"}


def readme(data):
    rows = [r for r in ROWS if r[0] not in NOT_IN_README]
    cols = {key: column(data, key) for key, *_ in rows}
    best = {}
    for key, _, group, *_ in rows:
        for i in range(3):
            v = cols[key][i]
            if v is not None:
                best[(group, i)] = min(best.get((group, i), v), v)
    print(
        "| Model | Group | NASA nMASE (14 datasets) | Operational sensor nMASE (16 datasets) | CPU | GPU, plain PyTorch | GPU, custom kernels |"
    )
    print("|---|---|---:|---:|---:|---:|---:|")
    for key, label, group, nasa, ops, bn, bo in rows:
        cells = []
        for i in range(3):
            v = cols[key][i]
            s = ms(v)
            peers = sum(1 for r in rows if r[2] == group and cols[r[0]][i] is not None)
            if (
                v is not None and peers > 1 and v <= best[(group, i)] * 1.01
            ):  # within 1% of the best of the group: a tie
                s = f"**{s}**"
            cells.append(s)
        print(
            f"| {label} | {group} | {'**' + nasa + '**' if bn else nasa} | {'**' + ops + '**' if bo else ops} | "
            + " | ".join(cells)
            + " |"
        )


def everything(data):
    order = {key: i for i, (key, *_) in enumerate(ROWS)}
    rows = sorted(
        data.values(),
        key=lambda d: (
            order[d["model"]],
            d["device"] != "cpu",
            d["role"] != "plain",
            d["config"],
        ),
    )
    print(
        "| Model | Device | Variant | torch | Cases | Median | Mean | 95th percentile | What |"
    )
    print("|---|---|---|---|---:|---:|---:|---:|---|")
    for d in rows:
        cases = f"{d['cases']:,}" + (
            "" if not d["even_subset"] else f" of {d['cases_total']:,}"
        )
        torch = d["environment"]["torch"].split("+")[0]
        mark = "default" if d["is_package_default"] else "option"
        print(
            f"| {d['label']} | {'GPU' if d['device'] == 'cuda' else 'CPU'} | `{d['config']}` ({mark}) | {torch} | {cases} | "
            f"{ms(d['median_ms'])} | {ms(d['mean_ms'])} | {ms(d['p95_ms'])} | {d['note']} |"
        )


def lengths(data):
    keys = ["64", "128", "256", "512", "1024", "2048"]
    order = {key: i for i, (key, *_) in enumerate(ROWS)}
    rows = sorted(
        [d for d in data.values() if d["device"] == "cuda" and d["is_package_default"]],
        key=lambda d: (order[d["model"]], d["role"] != "plain"),
    )
    print("| Model | Variant | " + " | ".join(f"{k}" for k in keys) + " |")
    print("|---|---|" + "---:|" * len(keys))
    for d in rows:
        by = d["by_length_median_ms"]
        print(
            f"| {d['label']} | `{d['config']}` | "
            + " | ".join(ms(by.get(k)) if k in by else DASH for k in keys)
            + " |"
        )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "readme"
    sys.stdout.reconfigure(encoding="utf-8")
    {"readme": readme, "all": everything, "lengths": lengths}[mode](load())
