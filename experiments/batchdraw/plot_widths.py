"""Draw the width schedules used in docs/batchdraw-sampling.md.

uv run --with matplotlib python experiments/batchdraw/plot_widths.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sampling import LADDER
from widths import SHAPES, staged_widths

from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.tree import tree_widths

BATCH = 200
LEVELS = [sigma for sigma, _ in LADDER]
SIGMAS = edm_sample_schedule(200, device=torch.device("cpu"), rho=7).tolist()[:-1]
INK, MUTED = "#191919", "#666666"


def draw(ax, shape, first, colour, name):
    levels = tuple(zip(LEVELS, staged_widths(shape, first, BATCH, len(LEVELS))))
    widths = tree_widths(SIGMAS, BATCH, levels)
    label = f"{name} ({200 * BATCH / sum(widths):.2f}×)"
    ax.step(range(200), widths, where="post", color=colour, lw=2, label=label)


def main():
    style = {"font.size": 9.5, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED}
    style |= {"text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED}
    plt.rcParams.update(style)
    figure, (shapes, starts) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for shape, colour in zip(SHAPES, ("#257de0", "#f47230", "#00b894")):
        draw(shapes, shape, 8, colour, shape.capitalize())
    for first, colour in ((32, "#8fdccb"), (16, "#33c6a9"), (8, "#00967a"), (4, "#00493b")):
        draw(starts, "exponential", first, colour, f"$W_0$ = {first}")
    shapes.set_title("Three shapes, each starting from 8 trajectories", loc="left", fontsize=11)
    starts.set_title("Exponential shape, different starting widths", loc="left", fontsize=11)
    changes = [sum(sigma > level for sigma in SIGMAS) for level in LEVELS]
    ticks = [0, *changes, 199]
    names = [f"{SIGMAS[0]:.0f}", *(f"{level:g}" for level in LEVELS), "0"]
    for ax in (shapes, starts):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(ticks, names)
        ax.set_xlim(0, 199)
        ax.set_ylim(0, 210)
        ax.set_xlabel("Noise level in Å, spaced by denoising step (200 steps, ρ = 7)")
        ax.legend(frameon=False, loc="upper left", labelcolor=INK, title="Speed up in brackets")
    shapes.set_ylabel("Trajectories running in parallel")
    figure.tight_layout(w_pad=2.5)
    path = Path(__file__).parents[2] / "assets" / "batchdraw-widths.png"
    figure.savefig(path, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
