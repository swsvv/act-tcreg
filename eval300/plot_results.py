"""Success-rate bar charts for the 300-trial evaluation.

Writes two figures to figures/:
  act-tc-overall.png      task and first-grasp success per model (100 trials each, report)
  act-tc-task-success.png task success per model (README)

Error bars are Wilson 95% confidence intervals.

    uv run --no-project --with matplotlib python eval300/plot_results.py
"""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
TAB20 = plt.get_cmap("tab20").colors
MODELS = [("A", "ACT", TAB20[0]), ("R", "ACT + VCReg", TAB20[2]), ("C", "ACT + TCReg", TAB20[4])]
MEASURES = [("success", "Task success"), ("first_grasp", "First-grasp success")]
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
WIDTH = 0.26


def wilson(x: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for x successes out of n."""
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def style(ax: plt.Axes, title: str) -> None:
    """Percent axis with a light horizontal grid and no box."""
    if title:
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)


def bars(ax: plt.Axes, rows: list[dict], groups: list[tuple[str, str | None]], fmt: str, size: float) -> None:
    """One bar per model in each group; a group is (outcome column, start position or None for all)."""
    for i, (m, name, color) in enumerate(MODELS):
        xs, ys, err = [], [], [[], []]
        for g, (col, pos) in enumerate(groups):
            sel = [r for r in rows if r["model"] == m and pos in (None, r["position"])]
            k, n = sum(int(r[col]) for r in sel), len(sel)
            lo, hi = wilson(k, n)
            y = 100 * k / n
            xs.append(g + (i - 1) * (WIDTH + 0.02))
            ys.append(y)
            err[0].append(y - 100 * lo)
            err[1].append(100 * hi - y)
        ax.bar(xs, ys, WIDTH, color=color, label=name, edgecolor="white", linewidth=1)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for x, y, e in zip(xs, ys, err[1], strict=True):
            ax.text(x, y + e + 1.5, fmt.format(y), ha="center", va="bottom", fontsize=size, color=INK)
    ax.set_xticks(range(len(groups)))


def main() -> None:
    """Read the unblinded results and write both figures."""
    with (HERE / "results" / "results_unblinded.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 300
    FIG.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.6, 3.5), constrained_layout=True)
    style(ax, "")  # no title: the README caption describes the figure
    bars(ax, rows, [(col, None) for col, _ in MEASURES], "{:.0f}%", 10)
    ax.set_xticks(range(len(MEASURES)), [t for _, t in MEASURES])
    fig.legend(frameon=False, loc="outside upper center", ncols=3, fontsize=9.5)
    fig.savefig(FIG / "act-tc-overall.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.6, 3.4), constrained_layout=True)
    style(ax, "")  # README figure: task success only
    bars(ax, rows, [("success", None)], "{:.0f}%", 10)
    ax.set_xticks([0], ["Task success"])
    ax.set_xlim(-0.6, 0.6)
    fig.legend(frameon=False, loc="outside upper center", ncols=3, fontsize=8.5)
    fig.savefig(FIG / "act-tc-task-success.png", dpi=200)
    plt.close(fig)

    print("wrote", FIG / "act-tc-overall.png", FIG / "act-tc-task-success.png")


if __name__ == "__main__":
    main()
