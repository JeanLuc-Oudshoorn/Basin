"""Plots of the MOSFET aging data of the NASA benchmark and of Basin's forecasts there.

python experiments/claude_review/mosfet_2026-11-29/mosfet_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "14_nasa_benchmark"))
from nasa_tables import read_tables  # noqa: E402

HERE = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "05_benchmarks" / "NASA_processed"
RUN = ROOT / "results/model/nasa_benchmark/20261129T142713Z_epoch3_step4526436"
HORIZON = 112
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
COLOURS = {
    "truth": INK,
    "basin": "#c2410c",
    "timestral": "#2563eb",
    "naive": "#9ca3af",
}
CHANNEL = ["#2563eb", "#c2410c", "#059669", "#7c3aed", "#b45309"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.grid(color=GRID, linewidth=0.5, alpha=0.6)


def tables():
    return {
        t.name: t for t in read_tables(PROCESSED / "tables" / "mosfet_aging.parquet")
    }


def cases_and_forecasts():
    cases = pd.read_parquet(PROCESSED / "cases.parquet")
    keep = (cases["dataset"] == "mosfet_aging").to_numpy()
    forecasts = {
        m: np.load(RUN / "forecasts" / f"{m}.npz")["quantiles"][keep]
        for m in ("basin", "timestral", "naive")
    }
    scores = pd.read_parquet(RUN / "per_case.parquet")
    return (
        cases[keep].reset_index(drop=True),
        forecasts,
        scores[keep].reset_index(drop=True),
    )


def gallery(all_tables, names, path, title):
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 1.9 * len(names)))
    for ax, name in zip(np.atleast_1d(axes), names):
        t = all_tables[name]
        for i, column in enumerate(t.columns):
            x = t.values[:, i].astype(float)
            span = np.ptp(x) or 1.0
            ax.plot(
                (x - x.min()) / span + 1.15 * i,
                color=CHANNEL[i % len(CHANNEL)],
                linewidth=0.7,
                label=column,
            )
        ax.set_yticks([])
        ax.set_title(
            f"{name}  ({len(t.values):,} rows, step {t.step})",
            fontsize=8,
            loc="left",
            color=INK,
        )
        style(ax)
    np.atleast_1d(axes)[0].legend(
        fontsize=7, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.25), frameon=False
    )
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def case_panel(ax, case, forecasts, scores, index, shown=256):
    values = np.asarray(case["values"], dtype=float)
    context = int(case["context_length"])
    history, future = values[:context], values[context:]
    start = max(0, context - shown)
    x_hist = np.arange(start, context)
    x_fut = np.arange(context, context + len(future))
    ax.plot(x_hist, history[start:], color=COLOURS["truth"], linewidth=0.8)
    ax.plot(x_fut, future, color=COLOURS["truth"], linewidth=0.8, linestyle=":")
    basin = forecasts["basin"][index]
    ax.fill_between(
        x_fut, basin[0], basin[-1], color=COLOURS["basin"], alpha=0.15, linewidth=0
    )
    ax.plot(x_fut, basin[4], color=COLOURS["basin"], linewidth=1.1, label="Basin")
    ax.plot(
        x_fut,
        forecasts["timestral"][index][4],
        color=COLOURS["timestral"],
        linewidth=1.1,
        label="Timestral",
    )
    ax.axvline(context, color=MUTED, linewidth=0.5)
    low, high = np.percentile(np.concatenate([history[start:], future]), [0, 100])
    pad = 0.25 * ((high - low) or 1.0)
    ax.set_ylim(low - pad, high + pad)
    row = scores.loc[index]
    ax.set_title(
        f"{case['table']} · {case['target']} · {context} pts\n"
        f"MASE Basin {row.basin_mase:.2f}, Timestral {row.timestral_mase:.2f}, naive {row.naive_mase:.2f}",
        fontsize=7,
        loc="left",
        color=INK,
    )
    style(ax)


def worst_cases(cases, forecasts, scores, kind, path, title, count=12):
    chosen = scores[scores["kind"] == kind].copy()
    # Where Basin loses most to Timestral, in absolute MASE.
    chosen["loss"] = chosen["basin_mase"] - chosen["timestral_mase"]
    chosen = chosen.sort_values("loss", ascending=False).head(count)
    columns = 3
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 2.6 * rows))
    for ax, index in zip(axes.ravel(), chosen.index):
        case_panel(ax, cases.loc[index], forecasts, scores, index)
    for ax in axes.ravel()[len(chosen) :]:
        ax.set_visible(False)
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    all_tables = tables()
    names = sorted(all_tables)
    steady = [n for n in names if "_steady_" in n]
    transient = [n for n in names if "_transient_" in n]
    rng = np.random.default_rng(13)
    gallery(
        all_tables,
        sorted(rng.choice(steady, 6, replace=False), key=names.index),
        HERE / "mosfet_steady_logs.png",
        "MOSFET aging: slow logs (every 0.4 s), each sensor scaled to its own range",
    )
    gallery(
        all_tables,
        sorted(rng.choice(transient, 6, replace=False), key=names.index),
        HERE / "mosfet_switching_waveforms.png",
        "MOSFET aging: oscilloscope captures of switching, each channel scaled to its own range",
    )
    cases, forecasts, scores = cases_and_forecasts()
    worst_cases(
        cases,
        forecasts,
        scores,
        "waveform",
        HERE / "mosfet_basin_worst_waveforms.png",
        "Waveform cases where Basin loses most to Timestral (dotted: truth; band: Basin 10%-90%)",
    )
    worst_cases(
        cases,
        forecasts,
        scores,
        "continuous",
        HERE / "mosfet_basin_worst_logs.png",
        "Slow-log cases where Basin loses most to Timestral (dotted: truth; band: Basin 10%-90%)",
    )


if __name__ == "__main__":
    main()
