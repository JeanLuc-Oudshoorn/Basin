"""Plots of a NASA benchmark run: how the errors and the latencies are spread.

Four figures, written as PNG next to the leaderboard:

* error_distribution.png: every model's MASE from its easiest to its most
  difficult case, all datasets together.
* error_by_difficulty.png: every model's MASE against the naive forecast's,
  from the cases that are easy for naive to the ones that are difficult.
* error_by_dataset.png: per dataset, the easy, middle and difficult case of
  every model.
* latency_distribution.png: how long single forecasts took.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from nasa_scoring import NAMES, REFERENCE

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
# One colour per model, whichever models a run holds.
COLOURS = {
    "basin": "#2a78d6",
    "timestral": "#eb6834",
    "timeh2o": "#1baf7a",
    "chronos2": "#eda100",
    "chronos3": "#e34948",
    "holtwinters": "#e87ba4",
    "autotheta": "#008300",
    "autoarima": "#7a5c00",
    "naive": "#6250d6",
}
# For a model that has no colour of its own (Chronos-3 took the red).
SPARE = "#8a8984"


def colour(model):
    return COLOURS.get(model, SPARE)


def label(model):
    return NAMES.get(model, model).replace(" (last value)", "")


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle):
    """Title and subtitle at fixed distances from the top, whatever the height."""
    height = fig.get_figheight()
    fig.suptitle(
        title,
        x=0.012,
        y=1 - 0.08 / height,
        ha="left",
        va="top",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )
    fig.text(
        0.012, 1 - 0.34 / height, subtitle, ha="left", va="top", fontsize=9, color=MUTED
    )


def _end_labels(ax, ends, x, log=True):
    """Model names at the line ends, pushed apart where they would overlap."""
    ends = sorted(ends)
    low, high = ax.get_ylim()
    span = np.log10(high / low) if log else high - low
    gap = 0.045 * span
    position = None
    for value, model in ends:
        at = np.log10(value) if log else value
        position = at if position is None else max(at, position + gap)
        y = 10**position if log else position
        ax.plot(
            [x], [value], marker="o", markersize=4, color=colour(model), clip_on=False
        )
        ax.annotate(
            label(model),
            (x, y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            annotation_clip=False,
        )


def _figure(width=9.6, height=5.2):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(width, height), dpi=160, facecolor=SURFACE)
    return fig, ax


def error_distribution(scored, path, cases, name="NASA prognostics benchmark"):
    """MASE of every model from its easiest to its most difficult case."""
    fig, ax = _figure()
    _style(ax)
    percent = np.linspace(1, 99, 197)
    ends = []
    for model, frame in scored.items():
        values = np.percentile(frame.mase.to_numpy(), percent)
        ax.plot(percent, values, color=colour(model), linewidth=2, label=label(model))
        ends.append((values[-1], model))
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 10, 25, 50, 75, 90, 100])
    ax.axhline(1, color=MUTED, linewidth=1, zorder=1)
    ax.set_xlabel(
        "Cases in order of the model's own error: percentile "
        "(0 = its easiest case, 100 = its most difficult)",
        color=MUTED,
    )
    ax.set_ylabel("MASE of the case (log scale)", color=MUTED)
    ax.set_ylim(bottom=0.02)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncols=4, labelcolor=INK)
    _title(
        fig,
        "Forecast error from easy to difficult cases",
        f"{name[:1].upper()}{name[1:]}, {cases:,} cases. Lower is better; at 1 the "
        "error equals the series' usual step.",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def error_by_difficulty(scored, path, cases):
    """MASE against the naive forecast's, by how difficult naive finds the case."""
    if REFERENCE not in scored:
        return False
    base = scored[REFERENCE].mase.to_numpy()
    order = np.argsort(base, kind="stable")
    place = (np.arange(len(order)) + 0.5) / len(order) * 100
    centres = np.arange(5, 95.5, 1.0)
    fig, ax = _figure()
    _style(ax)
    ends = []
    floor = 1e-6  # a perfect forecast would have no logarithm
    for model, frame in scored.items():
        if model == REFERENCE:
            continue
        ratio = np.log(
            np.maximum(frame.mase.to_numpy()[order], floor)
            / np.maximum(base[order], floor)
        )
        line = np.array(
            [
                np.exp(np.median(ratio[(place >= c - 5) & (place < c + 5)]))
                for c in centres
            ]
        )
        ax.plot(centres, line, color=colour(model), linewidth=2, label=label(model))
        ends.append((line[-1], model))
    ax.axhline(1, color=colour(REFERENCE), linewidth=1.5, zorder=1)
    ax.annotate(
        "Naive",
        (0, 1),
        xytext=(4, 4),
        textcoords="offset points",
        color=INK,
        fontsize=9,
    )
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 10, 25, 50, 75, 90, 100])
    low, high = ax.get_ylim()
    ticks = [
        t for t in (0.1, 0.2, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 5, 10) if low <= t <= high
    ]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(
        "Case difficulty: percentile of the naive forecast's MASE "
        "(0 = easiest, 100 = most difficult)",
        color=MUTED,
    )
    ax.set_ylabel("MASE divided by naive's, median case (log scale)", color=MUTED)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncols=3, labelcolor=INK)
    _title(
        fig,
        "Where the models beat the naive forecast",
        f"{cases:,} cases, each compared with the naive forecast of the same case. "
        "Below 1 is better than naive. Median over a sliding tenth of the cases.",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return True


def _ranges(ax, rows, low, high):
    """One horizontal range per model: 10th to 90th percentile, median marked."""
    for position, (model, values) in enumerate(rows):
        p10, p25, p50, p75, p90 = np.clip(
            np.percentile(values, [10, 25, 50, 75, 90]), low, high
        )
        ax.plot(
            [p10, p90],
            [position] * 2,
            color=colour(model),
            linewidth=1.5,
            solid_capstyle="round",
        )
        ax.plot(
            [p25, p75],
            [position] * 2,
            color=colour(model),
            linewidth=6,
            solid_capstyle="round",
        )
        ax.plot(
            [p50],
            [position],
            marker="o",
            markersize=5,
            color=SURFACE,
            markeredgecolor=INK,
            markeredgewidth=1,
            zorder=5,
        )


def error_by_dataset(scored, cases_table, titles, path):
    """Small multiples: per dataset the spread of every model's MASE."""
    models = list(scored)
    datasets = list(dict.fromkeys(cases_table.dataset))
    columns = 4
    rows = int(np.ceil(len(datasets) / columns))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12.8, 1.1 + rows * (0.75 + 0.2 * len(models))),
        dpi=160,
        facecolor=SURFACE,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    low, high = 0.05, 200
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, dataset in zip(axes.ravel(), datasets):
        ax.set_visible(True)
        _style(ax)
        chosen = cases_table.loc[cases_table.dataset == dataset, "case"]
        ranges = [
            (m, scored[m][scored[m].case.isin(chosen)].mase.to_numpy()) for m in models
        ]
        _ranges(ax, ranges, low, high)
        ax.axvline(1, color=MUTED, linewidth=1, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(low, high)
        ax.set_title(
            f"{titles.get(dataset, dataset)} ({len(chosen)})",
            loc="left",
            fontsize=9.5,
            color=INK,
        )
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([label(m) for m in models], color=INK, fontsize=9)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        )
        ax.tick_params(labelbottom=True)
        ax.grid(False, axis="y")
    _title(
        fig,
        "Forecast error per dataset: easy, typical and difficult cases",
        "MASE of single cases (log scale; lower is better). Thin line: 10th to 90th "
        "percentile of the cases. Thick line: middle half. Dot: median. Number of "
        "cases in brackets.",
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def latency_distribution(scored, cases_table, path, machine):
    """Left: the spread of single-forecast times. Right: median by context length."""
    models = sorted(scored, key=lambda m: scored[m].seconds.median())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.8, 5.0), dpi=160, facecolor=SURFACE, width_ratios=(1, 1)
    )
    _style(left)
    _style(right)
    times = {m: 1000 * scored[m].seconds.to_numpy() for m in models}
    low = 10 ** np.floor(np.log10(min(np.percentile(t, 5) for t in times.values())))
    high = 10 ** np.ceil(np.log10(max(np.percentile(t, 95) for t in times.values())))
    for position, m in enumerate(models):
        p5, p25, p50, p75, p95 = np.percentile(times[m], [5, 25, 50, 75, 95])
        left.plot(
            [p5, p95],
            [position] * 2,
            color=colour(m),
            linewidth=1.5,
            solid_capstyle="round",
        )
        left.plot(
            [p25, p75],
            [position] * 2,
            color=colour(m),
            linewidth=6,
            solid_capstyle="round",
        )
        left.plot(
            [p50],
            [position],
            marker="o",
            markersize=5,
            color=SURFACE,
            markeredgecolor=INK,
            markeredgewidth=1,
            zorder=5,
        )
        left.annotate(
            f"{p50:,.0f} ms" if p50 >= 10 else f"{p50:.2g} ms",
            (p95, position),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    left.set_xscale("log")
    left.set_xlim(low, high * 6)
    left.set_yticks(range(len(models)))
    left.set_yticklabels([label(m) for m in models], color=INK)
    left.set_ylim(len(models) - 0.5, -0.5)
    left.grid(False, axis="y")
    left.set_xlabel("Milliseconds for one forecast (log scale)", color=MUTED)
    left.set_title(
        "Thin line: 5th to 95th percentile. Thick: middle half. Dot and number: median.",
        loc="left",
        fontsize=9,
        color=MUTED,
    )
    lengths = cases_table.set_index("case").context_length
    ends = []
    for m in models:
        grouped = (
            scored[m]
            .assign(length=lengths.loc[scored[m].case].to_numpy())
            .groupby("length")
            .seconds.median()
            * 1000
        )
        right.plot(
            grouped.index,
            grouped.to_numpy(),
            color=colour(m),
            linewidth=2,
            marker="o",
            markersize=5,
        )
        ends.append((grouped.to_numpy()[-1], m))
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(sorted(lengths.unique()))
    right.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}")
    )
    right.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    right.set_xlabel("Context length (points)", color=MUTED)
    right.set_ylabel("Median milliseconds (log scale)", color=MUTED)
    right.set_title("Median by context length", loc="left", fontsize=9, color=MUTED)
    _end_labels(right, ends, max(lengths) * 1.06)
    _title(
        fig,
        "Latency of a single forecast",
        f"One case per call, one call at a time, 112 points ahead. {machine}",
    )
    fig.tight_layout(rect=(0, 0, 0.93, 0.9))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_plots(
    output, cases_table, scored, titles, machine="", name="NASA prognostics benchmark"
):
    """All figures of a run; `scored` holds the same cases for every model."""
    count = len(next(iter(scored.values())))
    files = [
        "error_distribution.png",
        "error_by_dataset.png",
        "latency_distribution.png",
    ]
    error_distribution(scored, output / files[0], count, name)
    error_by_dataset(scored, cases_table, titles, output / files[1])
    latency_distribution(scored, cases_table, output / files[2], machine)
    if error_by_difficulty(scored, output / "error_by_difficulty.png", count):
        files.append("error_by_difficulty.png")
    return files
