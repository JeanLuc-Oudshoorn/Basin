"""Does a level that one sharp step reached stay, or step back?

A "step and hold" history: the last 128 points hold one level, then one sharp
step (at most 3 points wide) to another level that holds, flat on both sides,
for at least 16 points before the forecast starts. For each source this
counts such histories and how often the next 112 points go back to the first
level (closer to the old level than to the new one for 5 points or more).

Sources: the MOSFET and IGBT tables of the NASA benchmark (every sensor,
histories every 32 points), and the stored 512-point target windows of the
main generator as Basin was trained on it (`baseline_s1/s2`), after the
realism loop (`final_s1/s2`), and of the annealing generator (`b_full10000`).

python experiments/claude_review/mosfet_2026-11-29/step_hold_check.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "14_nasa_benchmark"))
from nasa_tables import read_tables  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLES = ROOT / "data/05_benchmarks/NASA_processed/tables"
REALISM = ROOT / "results/model/generator_realism/trials"
ANNEALING = ROOT / "results/model/annealing_generator/trials"
WINDOW, HORIZON, STRIDE = 128, 112, 32
FLAT, BIG, PLATEAU = 0.1, 0.6, 16


def step_hold(history):
    """(old level, new level, points held) if `history` is one step and hold."""
    span = np.ptp(history)
    if not span > 0:
        return None
    edge = int(np.argmax(np.abs(np.diff(history))))
    before, after = history[: max(0, edge - 1)], history[edge + 3 :]
    if len(before) < PLATEAU or len(after) < PLATEAU:
        return None
    old, new = np.median(before), np.median(after)
    jump = abs(new - old)
    if jump < BIG * span:
        return None
    if before.std() > FLAT * jump or after.std() > FLAT * jump:
        return None
    return old, new, len(after)


def outcome(future, old, new):
    """(goes back, first point that is back or None)."""
    back = np.abs(future - old) < np.abs(future - new)
    run = np.convolve(back, np.ones(5, dtype=int), mode="valid") == 5
    if not run.any():
        return False, None
    return True, int(np.argmax(run))


def scan(series, cuts):
    found = []
    for cut in cuts:
        shape = step_hold(series[cut - WINDOW : cut])
        if shape is None:
            continue
        back, when = outcome(series[cut : cut + HORIZON], shape[0], shape[1])
        found.append((back, when, shape[2]))
    return found


def summary(found, histories, units):
    back = [f for f in found if f[0]]
    long = [f for f in found if f[2] >= 48]
    return {
        "histories": histories,
        "units": units,
        "step_and_hold": len(found),
        "share_of_histories": len(found) / max(1, histories),
        "goes_back": len(back) / max(1, len(found)),
        "goes_back_after_48_points_held": (
            sum(f[0] for f in long) / len(long) if long else None
        ),
        "median_points_until_back": (
            float(np.median([f[1] for f in back])) if back else None
        ),
    }


def nasa(dataset, kind):
    found, histories, units = [], 0, 0
    for table in read_tables(TABLES / f"{dataset}.parquet"):
        if table.kind != kind:
            continue
        cuts = range(WINDOW, len(table.values) - HORIZON + 1, STRIDE)
        if not len(cuts):
            continue
        units += 1
        for column in table.values.T:
            column = column.astype(float)
            found += scan(column, cuts)
            histories += len(cuts)
    return summary(found, histories, units)


def windows(path):
    data = np.load(path, mmap_mode="r")
    cuts = range(WINDOW, data.shape[1] - HORIZON + 1, STRIDE)
    found = []
    for row in data:
        found += scan(np.asarray(row, dtype=float), cuts)
    return summary(found, len(data) * len(cuts), len(data))


def main():
    results = {
        "MOSFET waveforms": nasa("mosfet_aging", "waveform"),
        "MOSFET slow logs": nasa("mosfet_aging", "continuous"),
        "IGBT waveforms": nasa("igbt_aging", "waveform"),
        "IGBT slow logs": nasa("igbt_aging", "continuous"),
    }
    for label, path in [
        (
            "Main generator as trained (baseline_s1)",
            REALISM / "baseline_s1/windows.npy",
        ),
        (
            "Main generator as trained (baseline_s2)",
            REALISM / "baseline_s2/windows.npy",
        ),
        (
            "Main generator after realism loop (final_s1)",
            REALISM / "final_s1/windows.npy",
        ),
        (
            "Main generator after realism loop (final_s2)",
            REALISM / "final_s2/windows.npy",
        ),
        ("Annealing generator (b_full10000)", ANNEALING / "b_full10000/windows.npy"),
    ]:
        results[label] = windows(path)
    for label, row in results.items():
        print(
            label,
            json.dumps(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            ),
        )
    (HERE / "step_hold_check.json").write_text(json.dumps(results, indent=1))
    figure()


def figure():
    """Bar chart of the saved counts: how common the shape is, how often it goes back."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = json.loads((HERE / "step_hold_check.json").read_text())
    rows = [
        ("MOSFET waveforms", "MOSFET waveforms", "#c2410c"),
        ("IGBT waveforms", "IGBT waveforms", "#c2410c"),
        (
            "Main generator as trained (baseline_s1)",
            "Generator Basin was trained on",
            "#2563eb",
        ),
        (
            "Main generator after realism loop (final_s1)",
            "Generator after realism loop",
            "#2563eb",
        ),
        ("Annealing generator (b_full10000)", "Annealing generator", "#2563eb"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, key, title in [
        (axes[0], "share_of_histories", "Histories that are one step and hold"),
        (axes[1], "goes_back", "Of those: the next 112 points step back"),
    ]:
        values = [results[k][key] * 100 for k, _, _ in rows]
        ax.barh(range(len(rows)), values, color=[c for _, _, c in rows], height=0.6)
        for i, value in enumerate(values):
            ax.text(
                value + 0.6,
                i,
                f"{value:.1f}%",
                va="center",
                fontsize=8,
                color="#1f2328",
            )
        ax.set_yticks(range(len(rows)), [label for _, label, _ in rows], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.25 + 2)
        ax.set_title(title, fontsize=9, loc="left", color="#1f2328")
        ax.tick_params(colors="#6e7781", labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    axes[1].set_yticks([])
    fig.suptitle(
        "Real switching waveforms hold a new level; the generators' steps often go back",
        fontsize=11,
        x=0.01,
        ha="left",
        color="#1f2328",
    )
    fig.tight_layout()
    fig.savefig(HERE / "step_hold_real_vs_generators.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
