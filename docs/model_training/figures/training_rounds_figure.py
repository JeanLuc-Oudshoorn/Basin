"""Figure of Basin's three training rounds: flow diagram + waterfall of tokens per parameter."""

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
    fig = plt.figure(figsize=(12, 8.2), dpi=150, facecolor=th["surface"])
    flow = fig.add_axes([0.03, 0.70, 0.94, 0.27])
    ax = fig.add_axes([0.15, 0.11, 0.82, 0.52])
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

    # Waterfall: one horizontal bar per epoch (top to bottom), then the total.
    labels, lefts, widths, colours = [], [], [], []
    level = 0.0
    for i, (name, _, _, _, epochs, scale) in enumerate(ROUNDS):
        for e in range(epochs):
            step = PER_EPOCH_R1 * scale
            labels.append(f"{name}, epoch {e + 1}")
            lefts.append(level)
            widths.append(step)
            colours.append(th["series"][i])
            level += step
    total = level
    labels.append("Total")
    lefts.append(0)
    widths.append(total)
    colours.append(th["total"])

    ys = list(range(len(labels)))
    ax.barh(
        ys,
        widths,
        left=lefts,
        color=colours,
        height=0.72,
        edgecolor=th["surface"],
        linewidth=2,
        zorder=3,
    )
    for y in ys[:-1]:  # connectors from the end of one bar to the start of the next
        end = lefts[y] + widths[y]
        ax.plot(
            [end, end],
            [y + 0.36, y + 0.64],
            color=th["ink2"],
            lw=1,
            ls=(0, (2, 2)),
            zorder=2,
        )

    def label(y, x, text, **kw):
        ax.text(
            x,
            y,
            text,
            ha="left",
            va="center",
            color=th["ink"],
            fontsize=10.5,
            zorder=4,
            bbox=dict(facecolor=th["surface"], edgecolor="none", pad=1.5),
            **kw,
        )

    label(0, widths[0] + 0.8, "+13.3 per epoch")
    label(2, 40 + 0.8, "40 after round 1", fontweight="bold")
    label(3, lefts[3] + widths[3] + 0.8, "+4.5 per epoch")
    label(5, lefts[5] + widths[5] + 0.8, "53.4 after round 2", fontweight="bold")
    r3 = list(range(6, 10))
    ax.scatter(
        [lefts[y] + widths[y] for y in r3],
        r3,
        marker="D",
        s=46,
        color=th["series"][2],
        edgecolor=th["surface"],
        linewidth=1.5,
        zorder=5,
    )
    r3_end = lefts[9] + widths[9]
    ax.annotate(
        "4 epochs on real data: +0.08 per epoch, +0.3 in total\n(too small to see at this scale)",
        xy=(r3_end + 0.8, 7.5),
        xytext=(r3_end + 3, 7.5),
        ha="left",
        va="center",
        color=th["ink"],
        fontsize=10.5,
        zorder=4,
        bbox=dict(facecolor=th["surface"], edgecolor="none", pad=1.5),
        arrowprops=dict(arrowstyle="-", color=th["ink2"], lw=1),
    )
    label(
        len(ys) - 1,
        total + 0.8,
        f"≈{total:.0f} in total (≈12B tokens)",
        fontweight="bold",
    )

    ax.set_yticks(ys, labels, color=th["ink2"], fontsize=10)
    ax.set_ylim(len(ys) - 0.4, -0.6)  # first epoch at the top
    ax.set_xlim(0, 85)
    ax.set_xlabel("Cumulative tokens per parameter", color=th["ink2"], fontsize=11)
    ax.tick_params(axis="x", colors=th["ink2"], labelsize=10, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=th["grid"], lw=0.8, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(th["grid"])
    fig.text(
        0.03,
        0.655,
        "Training progress: tokens per parameter, by epoch (221.5M parameters)",
        color=th["ink"],
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.03,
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
