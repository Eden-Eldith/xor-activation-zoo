"""Draw the XOR geometries compared in the paper.

Panels: (A) four-point XOR, (B) dense XOR with the optimal single-projection
strip (Theorem 3.1), (C) the 4x4 checkerboard reproduced by two waves, and
(D) the optimal single-projection rule on the checkerboard (163/210).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon, Rectangle
import numpy as np


CLASS_COLOURS = {0: "#eaf3f8", 1: "#f9d498"}
INK = "#243642"
RIDGE = "#314b62"
ERROR = "#52626d"


def coordinate_axes(ax, title, limits, ticks):
    ax.set_title(title, loc="left", pad=8, fontweight="semibold")
    ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks, xlabel="$x$", ylabel="$y$")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(length=2.6, width=0.7, pad=2)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.7)


def four_point_xor(ax):
    coordinate_axes(ax, "(A) Four-point XOR", (-0.20, 1.20), [0, 1])
    ax.plot([0, 1], [1, 0], color=RIDGE, linestyle="--", linewidth=1.1)
    ax.annotate(
        "",
        xy=(0.72, 0.72),
        xytext=(0.30, 0.30),
        arrowprops={"arrowstyle": "->", "color": RIDGE, "linewidth": 1.1},
    )
    ax.text(0.63, 0.49, "$t=x+y$", ha="left", va="center")
    for x, y, label in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
        ax.scatter(x, y, s=140, color=CLASS_COLOURS[label], edgecolor=INK, linewidth=0.85, zorder=3)
        ax.text(x, y, str(label), ha="center", va="center", zorder=4)


def dense_xor(ax):
    coordinate_axes(ax, "(B) Dense XOR", (-1, 1), [-1, 0, 1])
    for i, x in enumerate((-1, 0)):
        for j, y in enumerate((-1, 0)):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=CLASS_COLOURS[i ^ j], linewidth=0))
    ax.axhline(0, color=INK, linewidth=0.6)
    ax.axvline(0, color=INK, linewidth=0.6)

    # The best x+y classifier predicts 1 inside the dashed band. Draw the
    # exact false-positive and false-negative polygons, including reflections.
    threshold = 2 / 3
    upper_right_fp = [(0, 0), (threshold, 0), (0, threshold)]
    northwest_fn = [(0, threshold), (threshold - 1, 1), (0, 1)]
    west_tip_fn = [(-1, 0), (-threshold, 0), (-1, 1 - threshold)]
    for region in (upper_right_fp, northwest_fn, west_tip_fn):
        for reflection in (-1, 1):
            ax.add_patch(
                Polygon(
                    reflection * np.asarray(region),
                    facecolor="none",
                    edgecolor=ERROR,
                    linewidth=0,
                    hatch="////",
                    zorder=3,
                )
            )
    for offset in (-threshold, threshold):
        start = max(-1, offset - 1)
        end = min(1, offset + 1)
        ax.plot([start, end], [offset - start, offset - end], "--", color=RIDGE, linewidth=1.2)

    ax.text(-0.51, 0.51, "1", ha="center", va="center")
    ax.text(0.51, -0.51, "1", ha="center", va="center")
    ax.text(-0.62, -0.62, "0", ha="center", va="center")
    ax.text(0.62, 0.62, "0", ha="center", va="center")


def checkerboard(ax):
    coordinate_axes(ax, "(C) 4×4 checkerboard", (-1, 1), [-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1"])
    for x in np.linspace(-0.75, 0.75, 4):
        for y in np.linspace(-0.75, 0.75, 4):
            # m=0 in the exact ungated witness. Its sign is constant within
            # each grid cell, so one interior point colours the full cell.
            score = np.cos(2 * np.pi * (x + y)) - np.cos(2 * np.pi * (x - y))
            label = int(score > 0)
            ax.add_patch(Rectangle((x - 0.25, y - 0.25), 0.5, 0.5, facecolor=CLASS_COLOURS[label], linewidth=0))
            ax.text(x, y, str(label), ha="center", va="center")
    for edge in (-0.5, 0, 0.5):
        ax.axhline(edge, color=INK, linewidth=0.6)
        ax.axvline(edge, color=INK, linewidth=0.6)


# Optimal single-projection rule on the 4x4 checkerboard: predict class 1
# for |x+y| < 2/7 or 4/5 < |x+y| < 4/3 (switch points s_k = k + n_{k-1}/(n_k+n_{k-1})
# in cell units, mapped to t = x + y).
CHECKER_SWITCHES = (-4 / 3, -4 / 5, -2 / 7, 2 / 7, 4 / 5, 4 / 3)


def clip_halfplane(poly, a, b, c):
    """Keep the part of a convex polygon with a*x + b*y <= c (Sutherland-Hodgman)."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            r = fp / (fp - fq)
            out.append((p[0] + r * (q[0] - p[0]), p[1] + r * (q[1] - p[1])))
    return out


def checkerboard_projection(ax):
    coordinate_axes(ax, "(D) Best single projection", (-1, 1), [-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1"])
    bands = list(zip((-2.0,) + CHECKER_SWITCHES, CHECKER_SWITCHES + (2.0,)))
    predictions = [0, 1, 0, 1, 0, 1, 0]
    for i in range(4):
        for j in range(4):
            x0, y0 = -1 + 0.5 * i, -1 + 0.5 * j
            label = (i + j) % 2
            ax.add_patch(Rectangle((x0, y0), 0.5, 0.5, facecolor=CLASS_COLOURS[label], linewidth=0))
            for (lo, hi), predicted in zip(bands, predictions):
                if predicted == label:
                    continue
                cell = [(x0, y0), (x0 + 0.5, y0), (x0 + 0.5, y0 + 0.5), (x0, y0 + 0.5)]
                piece = clip_halfplane(clip_halfplane(cell, 1, 1, hi), -1, -1, -lo)
                if len(piece) >= 3:
                    ax.add_patch(Polygon(piece, facecolor="none", edgecolor=ERROR, linewidth=0, hatch="////", zorder=3))
    for edge in (-0.5, 0, 0.5):
        ax.axhline(edge, color=INK, linewidth=0.6)
        ax.axvline(edge, color=INK, linewidth=0.6)
    for offset in CHECKER_SWITCHES:
        start = max(-1, offset - 1)
        end = min(1, offset + 1)
        ax.plot([start, end], [offset - start, offset - end], "--", color=RIDGE, linewidth=1.0, zorder=4)


def main():
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 10,
        "mathtext.fontset": "stix",
        "axes.labelpad": 2,
        "axes.titlesize": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "hatch.linewidth": 0.65,
        "pdf.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 2, figsize=(6.2, 6.15))
    figure.subplots_adjust(left=0.09, right=0.97, top=0.95, bottom=0.11, wspace=0.30, hspace=0.36)
    four_point_xor(axes[0, 0])
    dense_xor(axes[0, 1])
    checkerboard(axes[1, 0])
    checkerboard_projection(axes[1, 1])
    handles = [
        Patch(facecolor=colour, edgecolor=INK, linewidth=0.7, label=f"Target class {label}")
        for label, colour in CLASS_COLOURS.items()
    ]
    handles.append(Patch(facecolor="white", edgecolor=ERROR, hatch="////", label="Single-projection error in (B) and (D)"))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=3, frameon=False)
    output = Path(__file__).resolve().parent / "figures" / "projection-comparison.pdf"
    figure.savefig(output, metadata={"Title": "Four-point XOR, dense XOR and checkerboard parity with single-projection ceilings", "CreationDate": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
