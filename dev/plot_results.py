"""Draw the result figures in docs/ from docs/training-curves.json.

Four tokenizers, each followed by a model with the same compute per byte,
scored at every kept checkpoint: compression-ratio.png (shown in the README),
blimp.png and arc-easy.png.

    uv run --group docs python dev/plot_results.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "docs"
# One hue per tokenizer, in a fixed order checked for color-blind readers.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SHADE, LEADER, SURFACE = "#f3f3f3", "#bdbdbd", "#ffffff"
# Small sideways offsets, so that error bars at one checkpoint do not hide each other.
OFFSETS = [-0.009, -0.003, 0.003, 0.009]
WIDTH, HEIGHT, DPI = 8.6, 4.9, 150


def spread(values: list[float], gap: float) -> list[float]:
    """Label heights as near their values as possible and at least gap apart."""
    groups: list[list[int]] = []
    for i in sorted(range(len(values)), key=lambda i: values[i]):
        groups.append([i])
        # Merge with the group below while the two would overlap.
        while len(groups) > 1:
            below, above = groups[-2], groups[-1]
            top_below = fmean(values[j] for j in below) + (len(below) - 1) * gap / 2
            bottom_above = fmean(values[j] for j in above) - (len(above) - 1) * gap / 2
            if bottom_above - top_below >= gap:
                break
            groups[-2:] = [below + above]
    heights = [0.0] * len(values)
    for group in groups:
        start = fmean(values[j] for j in group) - (len(group) - 1) * gap / 2
        for k, j in enumerate(group):
            heights[j] = start + k * gap
    return heights


def figure(data, key, title, note, fmt, errors=None, step=None):
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=DPI, facecolor=SURFACE)
    points = 72 * HEIGHT
    top = 56 + 13 * (note.count("\n") + 1)  # room for the title and the note's lines
    ax = fig.add_axes((0.085, 48 / points, 0.555, 1 - (48 + top) / points))
    runs = data["runs"]
    end = max(p["gb"] for r in runs for p in r["points"])
    ax.axvspan(data["cooldown_start_gb"], end + 0.015, color=SHADE, zorder=0, lw=0)
    finals = []
    for k, (run, color) in enumerate(zip(runs, COLORS, strict=True)):
        xs = [p["gb"] for p in run["points"]]
        ys = [p[key] for p in run["points"]]
        if errors:
            xs = [x + OFFSETS[k] for x in xs]
            bars = [errors(y) for y in ys]
            ax.errorbar(xs, ys, yerr=bars, fmt="none", ecolor=color, elinewidth=1.6, zorder=2)
            ax.plot(xs, ys, color=color, lw=1.6, zorder=3, solid_capstyle="round")
            ax.plot(xs, ys, "o", ms=6.5, color=color, mec=SURFACE, mew=1.5, zorder=4)
        else:
            ax.plot(xs, ys, color=color, lw=2.2, zorder=3, solid_capstyle="round")
            ax.plot(xs[-1:], ys[-1:], "o", ms=8, color=color, mec=SURFACE, mew=1.5, zorder=4)
        finals.append((xs[-1], ys[-1]))
    if step:
        ax.yaxis.set_major_locator(MultipleLocator(step))
    # Names and final values at the right, joined to the line ends, at least
    # one line of text apart.
    low, high = ax.get_ylim()
    axes_points = ax.get_window_extent().height * 72 / DPI
    heights = spread([y for _, y in finals], 15 * (high - low) / axes_points)
    for (x, y), h, run in zip(finals, heights, runs, strict=True):
        ax.annotate(
            f"{run['label']}  {fmt(y)}", xy=(x, y), xytext=(1.25, h), textcoords="data",
            va="center", ha="left", fontsize=10.5, color=TEXT, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=LEADER, lw=0.8, shrinkA=0, shrinkB=5),
        )
    fig.text(0.035, 1 - 14 / points, title, fontsize=13, fontweight="bold", color=TEXT, va="top")
    fig.text(0.035, 1 - 38 / points, note, fontsize=9.5, color=MUTED, va="top", linespacing=1.4)
    ax.text(
        (data["cooldown_start_gb"] + end) / 2, 0.015, "cooldown",
        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=MUTED,
    )
    ax.set_xlim(0, end + 0.015)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v, axis=True)))
    ax.set_xlabel("Training text read (GB)", color=MUTED, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)
    return fig


def use_inter() -> None:
    """Draw text in Inter where the machine has it, else in matplotlib's DejaVu Sans."""
    for path in font_manager.findSystemFonts():
        if Path(path).stem in ("Inter-Regular", "Inter-Bold"):
            font_manager.fontManager.addfont(path)
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]


def ratio(v: float, axis: bool = False) -> str:
    return f"{v:.2f}"


def percent(v: float, axis: bool = False) -> str:
    return f"{v * 100:.0f}%" if axis else f"{v * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=DOCS / "training-curves.json", type=Path)
    parser.add_argument("--out", default=DOCS, type=Path, help="folder for the PNG files")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    questions = data["arc_easy_questions"]
    use_inter()
    figures = {
        "compression-ratio.png": figure(
            data, "compression_ratio",
            "Compression ratio on a 5 MB eval sample (higher is better)",
            "Compression ratio = 8 / bits per byte",
            ratio, step=0.25,
        ),
        "blimp.png": figure(
            data, "blimp",
            "BLiMP: share of 67,000 grammar pairs right",
            "Error bars: ±0.7 points, how much a score jitters between neighbouring\n"
            "checkpoints once the trend is taken out.",
            percent, errors=lambda y: data["blimp_error"], step=0.02,
        ),
        "arc-easy.png": figure(
            data, "arc_easy",
            "ARC-Easy: share of 5,197 science questions right",
            "Chance is about 25%. Error bars: one standard error from the number of questions.",
            percent, errors=lambda y: (y * (1 - y) / questions) ** 0.5, step=0.02,
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(args.out / name, facecolor=SURFACE)
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
