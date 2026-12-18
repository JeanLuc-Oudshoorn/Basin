"""Basin's lead over the next-best model against table difficulty (holdout).

Usage: python holdout_lead_by_difficulty.py RUN_FOLDER TARGET.png [LABEL]

LABEL is the name of the run in the figure titles (default "epoch 3"). The
comparison models are taken from the run: Chronos-3 and Holt-Winters are
drawn only where the run has them.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

run, target = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else "epoch 3"
tables = json.loads((run / "table_metrics.json").read_text(encoding="utf-8"))
LABELS = {
    "timestral": "Timestral",
    "timeh2o": "TimeH2O",
    "chronos3": "Chronos-3",
    "chronos": "Chronos-2",
}
# One colour per model, the same in every run.
COLOURS = {
    "timestral": "#2a78d6",
    "timeh2o": "#eb6834",
    "chronos": "#1baf7a",
    "holtwinters": "#eda100",
    "naive": "#e87ba4",
    "chronos3": "#7a5cc7",
}
neural = [n for n in LABELS if any(n in t for t in tables[:200])]
names = ["rwkv", *neural, "naive"]
NAIVE = len(names) - 1
m = np.array(
    [[t.get(n, {}).get("mase", np.nan) or np.nan for n in names] for t in tables],
    dtype=float,
)
m = m[np.isfinite(m).all(axis=1)]
order = np.argsort(m[:, NAIVE], kind="stable")
m = m[order]
count = len(m)
rank = (np.arange(count) + 0.5) / count * 100  # difficulty percentile
# The runner-up: the other neural model with the lowest median table MASE.
second = 1 + int(np.argmin(np.median(m[:, 1:NAIVE], axis=0)))
runner_up = LABELS[names[second]]
# Per table: how much lower Basin's MASE is than the runner-up's.
lead = 100 * (1 - m[:, 0] / m[:, second])
print("tables", count, "runner-up", runner_up)

# Smoothed density of the tables, normalised within each difficulty column so
# that the sparse ends are as visible as the middle.
low, high = -60, 60
grid, _, _ = np.histogram2d(rank, lead, bins=(100, 120), range=((0, 100), (low, high)))
grid = gaussian_filter(grid, sigma=(1.5, 1.5), mode="nearest")
grid = grid / grid.max(axis=1, keepdims=True)

# Median and middle half of the tables, in a sliding window of 4 percentiles.
centres = np.arange(1, 100, 0.5)
bands = np.array(
    [
        np.percentile(lead[(rank >= c - 2) & (rank < c + 2)], [25, 50, 75])
        for c in centres
    ]
)
log_ratio = np.log(m[:, 0] / m[:, second])
average = np.array(
    [
        100 * (1 - np.exp(log_ratio[(rank >= c - 2) & (rank < c + 2)].mean()))
        for c in centres
    ]
)

# The groups of the table in the document: lead of the group medians.
edges = [0, 10, 25, 50, 75, 90, 95, 100]
groups = []
for a, b in zip(edges, edges[1:]):
    rows = (rank >= a) & (rank < b)
    med = np.median(m[rows], axis=0)
    groups.append((a, b, 100 * (1 - med[0] / med[1:NAIVE].min())))
    print(
        a,
        b,
        rows.sum(),
        "medians",
        dict(zip(names, np.round(med, 3))),
        "lead",
        round(groups[-1][2], 1),
        "median of per-table lead",
        round(np.median(lead[rows]), 1),
        "Basin best on",
        round(100 * np.mean(lead[rows] > 0), 1),
        "more than 20% ahead on",
        round(100 * np.mean(lead[rows] > 20), 1),
    )
for index, name in enumerate(names[1:], start=1):
    print("Basin lower than", name, round(100 * np.mean(m[:, 0] < m[:, index]), 1))

INK, MUTED, GRID, SURFACE, BLUE, ORANGE = (
    "#0b0b0b",
    "#52514e",
    "#e4e3df",
    "#fcfcfb",
    "#2a78d6",
    "#eb6834",
)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=160, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", [SURFACE, "#b9d3f1", "#6ea5e3"]
)
ax.imshow(
    grid.T,
    origin="lower",
    extent=(0, 100, low, high),
    aspect="auto",
    cmap=cmap,
    vmin=0.03,
    vmax=1.0,
    zorder=1,
)
ax.axhline(0, color=MUTED, linewidth=1, zorder=2)
ax.plot(centres, bands[:, 0], color=BLUE, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
ax.plot(centres, bands[:, 2], color=BLUE, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
ax.plot(centres, bands[:, 1], color=BLUE, linewidth=2.2, zorder=4)
ax.plot(centres, average, color=ORANGE, linewidth=2.2, zorder=4)
for edge in edges[1:-1]:
    ax.axvline(edge, color=GRID, linewidth=0.8, zorder=1.5)
ax.set_xlim(0, 100)
ax.set_ylim(low, high)
ax.set_xticks(edges)
ax.set_yticks(range(low, high + 1, 20))
ax.set_yticklabels([f"{v:+d}%" if v else "0%" for v in range(low, high + 1, 20)])
ax.set_xlabel(
    "Table difficulty: percentile of the naive forecast's MASE (0 = easiest, 100 = hardest)",
    color=MUTED,
)
ax.set_ylabel(f"Basin's MASE below {runner_up}'s, per table", color=MUTED)
ax.tick_params(colors=MUTED, length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.text(1.5, 55, "Basin better", color=MUTED, fontsize=9, va="top")
ax.text(1.5, -55, "Basin worse", color=MUTED, fontsize=9, va="bottom")
handles = [
    plt.Line2D(
        [], [], color=BLUE, linewidth=2.2, label="Median table (sliding window)"
    ),
    plt.Line2D(
        [],
        [],
        color=BLUE,
        linewidth=1,
        linestyle=(0, (4, 3)),
        label="Middle half of the tables",
    ),
    plt.Line2D(
        [],
        [],
        color=ORANGE,
        linewidth=2.2,
        label="Average table (geometric mean, sliding window)",
    ),
    matplotlib.patches.Patch(
        color="#8fb9e9", label="Density of the tables at each difficulty"
    ),
]
ax.legend(
    handles=handles,
    loc="lower right",
    frameon=True,
    facecolor=SURFACE,
    edgecolor=GRID,
    fontsize=8.5,
    labelcolor=INK,
)
fig.suptitle(
    "Basin's lead over the runner-up grows with table difficulty",
    x=0.012,
    y=0.975,
    ha="left",
    fontsize=12,
    color=INK,
    fontweight="bold",
)
ax.set_title(
    f"Holdout set, {label}: {count:,} tables. Each table is compared with the "
    f"same table for {runner_up}.",
    loc="left",
    fontsize=9,
    color=MUTED,
    pad=8,
)
fig.tight_layout(rect=(0, 0, 1, 1.0))
target.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(target, facecolor=SURFACE)
print("saved", target)

# ---- Second figure: Basin's lead over every other model, by difficulty.
# The average table: geometric mean of the per-table MASE ratios in a sliding
# window of 4 percentiles. Holt-Winters is read from where
# `add_classical.py` wrote it, when the run has it.
others = [(LABELS[n], n) for n in neural]
every = m
classical = run / "holtwinters" / "table_metrics.json"
if classical.exists():
    holt_winters = {
        row["source"]: row["holtwinters"]["mase"]
        for row in json.loads(classical.read_text(encoding="utf-8"))
    }
    rows = []
    for t in tables:
        values = [t.get(n, {}).get("mase", np.nan) or np.nan for n in names]
        rows.append([*values, holt_winters.get(t["source"]) or np.nan])
    every = np.array(rows, dtype=float)
    every = every[np.isfinite(every).all(axis=1)]
    every = every[np.argsort(every[:, NAIVE], kind="stable")]
    others.append(("Holt-Winters", "holtwinters"))
others.append(("Naive", "naive"))
place = (np.arange(len(every)) + 0.5) / len(every) * 100
columns = {name: index for index, name in enumerate(names)}
columns["holtwinters"] = len(names)
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=160, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
ax.axhline(0, color=MUTED, linewidth=1, zorder=2)
for edge in edges[1:-1]:
    ax.axvline(edge, color=GRID, linewidth=0.8, zorder=1)
ends, peak = [], 0.0
for name, key in others:
    colour = COLOURS[key]
    ratio = np.log(every[:, 0] / every[:, columns[key]])
    line = np.array(
        [
            100 * (1 - np.exp(ratio[(place >= c - 2) & (place < c + 2)].mean()))
            for c in centres
        ]
    )
    ax.plot(centres, line, color=colour, linewidth=2, zorder=3, label=name)
    ends.append([line[-1], name, colour])
    peak = max(peak, line.max())
    print(
        name,
        "lead at percentiles 5, 50, 85, 97:",
        np.round(line[[8, 98, 168, 192]], 1),
        "highest",
        round(line.max(), 1),
    )
# Labels at the line ends, pushed apart where they would overlap.
ends.sort()
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 2.6)
for height, name, colour in ends:
    ax.plot([100.6], [height], marker="o", markersize=5, color=colour, clip_on=False)
    ax.text(101.6, height, name, color=INK, fontsize=9, va="center", clip_on=False)
ax.set_xlim(0, 100)
top = 10 * int(np.ceil(peak / 10)) + 10
ax.set_ylim(-10, top)
ax.set_xticks(edges)
ax.set_yticks(range(-10, top + 1, 10))
ax.set_yticklabels([f"{v:+d}%" if v else "0%" for v in range(-10, top + 1, 10)])
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.set_xlabel(
    "Table difficulty: percentile of the naive forecast's MASE (0 = easiest, 100 = hardest)",
    color=MUTED,
)
ax.set_ylabel("Basin's MASE below the other model's, average table", color=MUTED)
ax.tick_params(colors=MUTED, length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.legend(
    loc="upper left",
    frameon=True,
    facecolor=SURFACE,
    edgecolor=GRID,
    fontsize=8.5,
    labelcolor=INK,
    ncols=len(others),
)
fig.suptitle(
    "Basin's lead over every other model, by table difficulty",
    x=0.012,
    y=0.975,
    ha="left",
    fontsize=12,
    color=INK,
    fontweight="bold",
)
ax.set_title(
    f"Holdout set, {label}: {len(every):,} tables. Above 0%: Basin has the lower "
    "MASE. Geometric mean over a sliding window of tables.",
    loc="left",
    fontsize=9,
    color=MUTED,
    pad=8,
)
fig.tight_layout(rect=(0, 0, 0.9, 1.0))
second_figure = target.with_name(target.stem + "_all_models.png")
fig.savefig(second_figure, facecolor=SURFACE)
print("saved", second_figure)

# Percentiles of each model's own per-table scores, for the document. A MASE
# of exactly zero counts here; the figures leave such tables out because a
# ratio with zero is undefined.
for name in names:
    scores = np.array([t.get(name, {}).get("mase") for t in tables], dtype=float)
    scores = scores[np.isfinite(scores)]
    print(
        name,
        len(scores),
        "p5 p10 p25 p50 p75 p90 p95:",
        np.round(np.percentile(scores, [5, 10, 25, 50, 75, 90, 95]), 3),
    )
