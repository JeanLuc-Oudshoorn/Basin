"""Figure of Basin's three training rounds: flow diagram + waterfall of tokens per parameter.

Usage: python training_rounds_figure.py OUTPUT_DIR  (writes training_rounds_light.png and _dark.png)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out_dir = Path(sys.argv[1])
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

PER_EPOCH_R1 = 40 / 3
ROUNDS = [
    # name, subtitle, data, tables, epochs, tables relative to round 1
    (
        "Round 1",
        "Broad pre-training",
        "Synthetic data,\nbroad generator",
        "~11M tables",
        3,
        1.0,
    ),
    (
        "Round 2",
        "Realistic pre-training",
        "Synthetic data, generator\ntuned against real data",
        "~3.7M tables",
        3,
        3.7 / 11,
    ),
    ("Round 3", "Annealing", "Real operational data", "~66k tables", 4, 0.066 / 11),
]

THEMES = {
    "light": dict(
        surface="#ffffff",
        ink="#1f2328",
        ink2="#59636e",
        grid="#d1d9e0",
        box="#f6f8fa",
        series=["#2a78d6", "#eb6834", "#1baf7a"],
        total="#8c959f",
    ),
    "dark": dict(
        surface="#0d1117",
        ink="#f0f6fc",
        ink2="#9198a1",
        grid="#3d444d",
        box="#151b23",
        series=["#3987e5", "#d95926", "#199e70"],
        total="#656c76",
    ),
}


def draw(theme_name):
    th = THEMES[theme_name]
    fig = plt.figure(figsize=(12, 7.6), dpi=150, facecolor=th["surface"])
    flow = fig.add_axes([0.03, 0.70, 0.94, 0.27])
    ax = fig.add_axes([0.075, 0.09, 0.9, 0.52])
    for a in (flow, ax):
        a.set_facecolor(th["surface"])

    # Flow diagram.
    flow.set_xlim(0, 3)
    flow.set_ylim(0, 1)
    flow.axis("off")
    w, gap = 0.86, 0.14
    for i, (name, sub, data, tables, epochs, _) in enumerate(ROUNDS):
        x = i + gap / 2
        colour = th["series"][i]
        flow.add_patch(
            FancyBboxPatch(
                (x, 0.04),
                w,
                0.9,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=th["box"],
                edgecolor=th["grid"],
                linewidth=1,
            )
        )
        flow.add_patch(
            FancyBboxPatch(
                (x, 0.84),
                w,
                0.10,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=colour,
                edgecolor="none",
            )
        )
        flow.text(
            x + 0.04,
            0.70,
            f"{name} · {sub}",
            color=th["ink"],
            fontsize=13,
            fontweight="bold",
            va="center",
        )
        flow.text(
            x + 0.04,
            0.46,
            data,
            color=th["ink2"],
            fontsize=11,
            va="center",
            linespacing=1.3,
        )
        flow.text(
            x + 0.04,
            0.17,
            f"{tables}  ·  {epochs} epochs",
            color=th["ink"],
            fontsize=11.5,
            va="center",
        )
        if i < 2:
            flow.annotate(
                "",
                xy=(i + 1 + gap / 2 - 0.01, 0.5),
                xytext=(x + w + 0.01, 0.5),
                arrowprops=dict(
                    arrowstyle="-|>", color=th["ink2"], lw=1.6, mutation_scale=16
                ),
            )

    # Waterfall: one bar per epoch, then the total.
    labels, bottoms, heights, colours = [], [], [], []
    level = 0.0
    for i, (name, _, _, _, epochs, scale) in enumerate(ROUNDS):
        for e in range(epochs):
            step = PER_EPOCH_R1 * scale
            labels.append(f"R{i + 1}\nE{e + 1}")
            bottoms.append(level)
            heights.append(step)
            colours.append(th["series"][i])
            level += step
    total = level
    labels.append("Total")
    bottoms.append(0)
    heights.append(total)
    colours.append(th["total"])

    xs = list(range(len(labels)))
    ax.bar(
        xs,
        heights,
        bottom=bottoms,
        color=colours,
        width=0.72,
        edgecolor=th["surface"],
        linewidth=2,
        zorder=3,
    )
    for x in xs[:-1]:  # connectors
        top = bottoms[x] + heights[x]
        ax.plot(
            [x + 0.36, x + 0.64],
            [top, top],
            color=th["ink2"],
            lw=1,
            ls=(0, (2, 2)),
            zorder=2,
        )

    def label(x, y, text, **kw):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="bottom",
            color=th["ink"],
            fontsize=10.5,
            zorder=4,
            **kw,
        )

    label(0, heights[0] + 1, "+13.3 per epoch")
    label(2, 40 + 1, "40", fontweight="bold")
    label(3, bottoms[3] + heights[3] + 1, "+4.5 per epoch")
    label(5, bottoms[5] + heights[5] + 1, "53.4", fontweight="bold")
    r3_top = bottoms[9] + heights[9]
    r3 = list(range(6, 10))
    ax.scatter(
        r3,
        [bottoms[x] + heights[x] for x in r3],
        marker="D",
        s=46,
        color=th["series"][2],
        edgecolor=th["surface"],
        linewidth=1.5,
        zorder=5,
    )
    ax.annotate(
        "4 epochs on real data:\n+0.08 per epoch, +0.3 in total\n(too small to see at this scale)",
        xy=(7.5, r3_top + 0.6),
        xytext=(7.5, r3_top + 9),
        ha="center",
        va="bottom",
        color=th["ink"],
        fontsize=10.5,
        zorder=4,
        arrowprops=dict(arrowstyle="-", color=th["ink2"], lw=1),
    )
    label(len(xs) - 1, total + 1, f"≈{total:.0f}\n≈12B tokens", fontweight="bold")

    ax.set_xticks(xs, labels, color=th["ink2"], fontsize=9.5)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Cumulative tokens per parameter", color=th["ink2"], fontsize=11)
    ax.tick_params(axis="y", colors=th["ink2"], labelsize=10, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=th["grid"], lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(th["grid"])
    fig.text(
        0.075,
        0.645,
        "Training progress: tokens per parameter, by epoch (221.5M parameters)",
        color=th["ink"],
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.015,
        "Round 1 is counted; rounds 2 and 3 are extrapolated from it by number of tables. "
        "A token is a patch of 16 values of one series.",
        color=th["ink2"],
        fontsize=9.5,
    )
    path = out_dir / f"training_rounds_{theme_name}.png"
    fig.savefig(path, facecolor=th["surface"])
    plt.close(fig)
    print(path)


for name in THEMES:
    draw(name)
