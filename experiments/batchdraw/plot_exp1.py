"""Draw the main experiment 1 figure, and some alternatives, from results/exp1/.

uv run --with matplotlib python experiments/batchdraw/plot_exp1.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from bioemu2.denoising.edm import edm_sample_schedule

RESULTS = Path(__file__).parent / "results" / "exp1"
NAMES = {
    "trpcage": "Trp-cage",
    "bba": "BBA",
    "villin_hp35": "Villin HP35",
    "gb1": "GB1",
    "ubiquitin": "Ubiquitin",
    "calmodulin": "Calmodulin",
    "t4_lysozyme": "T4 lysozyme",
}
METRICS = {
    "rmsd": "RMSD",
    "distances": "Cα distances",
    "rg": "Radius of gyration",
    "backbone": "Backbone angles",
    "sidechain": "Side-chain angles",
    "pca": "Principal components",
    "energy": "Network energy",
}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # trees, calmodulin, BBA
GREY, INK, MUTED = "#b4b4b4", "#191919", "#666666"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
COLOURS = defaultdict(lambda: GREY, calmodulin=ORANGE, bba=AQUA)  # the two that limit the speedup
BATCH = 200
INSIDE = {"ha": "right", "va": "center", "color": "white"}  # labels inside bars
LEVELS = (100, 50, 20, 10, 5)
CURRENT = (32, 80, 80, 200, 200)  # the sampler's default widths, at the ladder's levels
BEST = "tree-8-16-80"
DRAWN = {  # trees drawn directly
    "tree": CURRENT,
    BEST: (8, 16, 80, 200, 200),
    "tree-8-8-80-80": (8, 8, 80, 80, 200),
    "ladder-100to5-200-7": (6, 12, 25, 50, 100),
    "tree-1-1-16-32-32": (1, 1, 16, 32, 32),
    "tree-1-1-4-4-8": (1, 1, 4, 4, 8),
}


def table(name):
    with (RESULTS / f"{name}.csv").open() as handle:
        return list(csv.DictReader(handle))


def load_plans():
    """Speedup and scores[protein, metric] of every tree for one batch size."""
    plans = defaultdict(dict)
    speeds = {}
    for row in table("frontier"):
        if int(row["size"]) == BATCH:
            widths = tuple(int(row[f"width_{level}"]) for level in LEVELS)
            plans[widths][row["protein"], row["metric"]] = float(row["score"])
            speeds[widths] = float(row["speedup"])
    return plans, speeds


def worst(scores, protein=None, metric=None):
    return max(v for (p, m), v in scores.items() if protein in (None, p) and metric in (None, m))


def fastest(plans, speeds, **only):
    return max((w for w in plans if worst(plans[w], **only) < 1), key=speeds.get)


def envelope(points):
    """Lowest score among all trees at least as fast as each speedup."""
    points = sorted(points, reverse=True)
    return [x for x, _ in points], np.minimum.accumulate([y for _, y in points])


def save(figure, name):
    folder = RESULTS / "figures"
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / f"{name}.png", dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def speed_of(run):
    """Speedup of a tree that was drawn directly, in structures denoised."""
    sigmas = edm_sample_schedule(200, device="cpu", rho=7).tolist()[:-1]
    widths = [next((w for s, w in zip(LEVELS, DRAWN[run]) if x > s), BATCH) for x in sigmas]
    return 200 * BATCH / sum(widths)


def drawn_so_far():
    """Trees drawn directly that are in the tables, slowest first."""
    present = {row["run"] for row in table("batches")}
    return sorted(present & DRAWN.keys(), key=speed_of)


def presented():
    """The best tree once it has been drawn directly, and until then the current default."""
    return BEST if BEST in drawn_so_far() else "tree"


def score_axis(ax):
    ax.set_yscale("log")
    ax.set_ylim(0.1, 150)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.axhspan(0.1, 1, color="#f3f3f3", lw=0, zorder=0)
    ax.axhline(1, color=INK, lw=1)
    ax.set_xlabel("Speedup over the default sampler (×)")
    ax.set_ylabel("Worst score (error / batch noise)")


def main_figure(plans, speeds):
    """One row: the trade-off, validity, diversity, and the measured speedup."""
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.3), width_ratios=(1.25, 1, 1, 1))
    pareto_all(axes[0], plans, speeds)
    validity(axes[1])
    diversity(axes[2])
    measured_speedup(axes[3])
    figure.tight_layout(w_pad=3)
    for ax, letter in zip(axes, "abcd"):
        ax.text(-0.13, 1.045, letter, transform=ax.transAxes, fontsize=14, weight="bold")
    save(figure, "main")


def against_speedup(ax, values):
    """One line per protein through the default sampler (1x) and every tree drawn directly.

    ``values[protein, run]`` are percentages.
    """
    runs = drawn_so_far()
    x = [1.0, *(speed_of(run) for run in runs)]
    for protein in sorted(NAMES, key=lambda p: p in COLOURS):
        y = [values[protein, run] for run in ("default", *runs)]
        ax.plot(x, y, color=COLOURS[protein], lw=2, marker="o", ms=6, mec="white")
    ax.axvline(speed_of(presented()), color=BLUE, lw=1, zorder=0)
    ax.set_xlim(0.95, 3.35)
    ax.set_xlabel("Speedup of the tree (×)")


def validity(ax):
    found = defaultdict(list)
    for row in table("batches"):
        found[row["protein"], row["run"]].append(100 * float(row["valid"]))
    values = {key: np.mean(x) for key, x in found.items()}
    against_speedup(ax, values)
    ax.set_ylim(min(90, min(values.values()) - 2), 101)
    ax.set_ylabel("Valid structures (%)")
    ax.set_title("Structural validity", loc="left")


def diversity(ax):
    """Mean RMSD within a batch, relative to samples of different batches.

    Samples of different batches are independent, so this is the default sampler's diversity. Using
    the same run for both cancels most of the noise.
    """
    values = {}
    for row in table("errors"):
        if row["metric"] == "rmsd":
            within, clumping = float(row["diversity"]), float(row["clumping"])
            values[row["protein"], row["run"]] = 100 * within / (within + clumping)
    against_speedup(ax, values)
    ax.set_ylim(min(90, min(values.values()) - 2), 101)
    ax.set_ylabel("Mean pairwise RMSD in a batch (% of default)")
    ax.set_title("Sample diversity", loc="left")
    for protein, name in (("calmodulin", "Calmodulin"), ("bba", "BBA"), (None, "Other proteins")):
        ax.plot([], [], color=COLOURS[protein], lw=2, label=name)
    ax.legend(frameon=False, loc="lower left")


def measured_speedup(ax):
    """Time of the default sampler over time of the tree, both drawn by one job on one GPU."""
    run, seconds = presented(), defaultdict(list)
    for row in table("batches"):
        seconds[row["protein"], row["run"]].append(float(row["seconds"]))
    base = "default-timed" if run == BEST else "default"
    ratio = {p: np.median(seconds[p, base]) / np.median(seconds[p, run]) for p in NAMES}
    for i, protein in enumerate(reversed(NAMES)):
        ax.barh(i, ratio[protein], height=0.6, color=BLUE, lw=0)
        ax.text(ratio[protein] - 0.05, i, f"{ratio[protein]:.2f}×", **INSIDE)
    ax.axvline(1, color=INK, lw=1)
    ax.set_yticks(range(len(NAMES)), [NAMES[p] for p in reversed(NAMES)])
    ax.set_xlim(0, 2.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Measured speedup, same GPU (×)")
    ax.set_title(f"Time for 200 samples, {speed_of(run):.2f}× tree", loc="left")


def pareto_all(ax, plans, speeds):
    score_axis(ax)
    x, y = [speeds[w] for w in plans], [worst(plans[w]) for w in plans]
    ax.scatter(x, y, s=9, color="#cfcfcf", lw=0)
    ax.step(*envelope(zip(x, y)), where="post", color=BLUE, lw=2)
    best = fastest(plans, speeds)
    for widths, colour, name, offset in (
        (best, BLUE, "Best tree", (12, -22)),
        (CURRENT, INK, "Current tree", (-12, -20)),
    ):
        point = speeds[widths], worst(plans[widths])
        ax.scatter(*point, s=70, color=colour, edgecolor="white", lw=1.5, zorder=4)
        ax.annotate(
            f"{name}, {speeds[widths]:.2f}×",
            point,
            offset,
            textcoords="offset points",
            ha="left" if offset[0] > 0 else "right",
        )
    if presented() == BEST:
        rows = [row for row in table("errors") if row["run"] == BEST]
        # Sharing cannot change the distribution of single samples, so the error is all clumping.
        row = max(rows, key=lambda row: float(row["clumping"]) / float(row["noise"]))
        score, error = (float(row[k]) / float(row["noise"]) for k in ("clumping", "clumping_error"))
        style = {"fmt": "D", "ms": 7, "mfc": "white", "mew": 1.8, "lw": 1.8, "zorder": 5}
        bars = [[min(error, score - 0.1)], [error]]
        ax.errorbar(
            speed_of(BEST), score, bars, color=INK, label="Best tree, drawn directly", **style
        )
        ax.legend(frameon=False, loc="upper left", borderaxespad=0)
    ax.text(3.27, 0.115, "Acceptable: below 1", ha="right", va="bottom", color=MUTED)
    ax.set_xlim(1, 3.3)
    ax.set_title("Predicted worst-case error of every tree", loc="left")


def pareto_proteins(plans, speeds):
    figure, ax = plt.subplots(figsize=(7, 4.6))
    score_axis(ax)
    for protein in sorted(NAMES, key=lambda p: p in COLOURS):
        x, y = envelope((speeds[w], worst(plans[w], protein=protein)) for w in plans)
        ax.step(x, y, where="post", color=COLOURS[protein], lw=2)
    for x, y, name in ((2.42, 3.6, "Calmodulin"), (2.6, 2.2, "BBA"), (3.0, 0.2, "GB1")):
        side = (
            {"ha": "right", "va": "bottom"} if name == "Calmodulin" else {"ha": "left", "va": "top"}
        )
        ax.text(x, y, name, **side)
    ax.plot([], [], color=GREY, lw=2, label="GB1, trp-cage, ubiquitin, villin HP35, T4 lysozyme")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.text(1.03, 0.86, "Acceptable: below 1", va="top", color=MUTED)
    ax.set_xlim(1, max(speeds.values()) + 0.02)
    ax.set_title("Lowest error reachable at each speedup, by protein", loc="left")
    save(figure, "pareto-by-protein")


def speedup_dots(plans, speeds):
    figure, ax = plt.subplots(figsize=(7, 3.9))
    top = {p: speeds[fastest(plans, speeds, protein=p)] for p in NAMES}
    order = sorted(NAMES, key=top.get)
    for i, protein in enumerate(order):
        each = [speeds[fastest(plans, speeds, protein=protein, metric=m)] for m in METRICS]
        ax.plot([top[protein], max(each)], [i, i], color="#dedede", lw=2, zorder=1)
        ax.scatter(each, [i] * len(each), s=28, color=GREY, lw=0, zorder=2)
        ax.scatter(top[protein], i, s=80, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
        ax.text(top[protein], i + 0.2, f"{top[protein]:.2f}×", ha="center", va="bottom")
    shared = speeds[fastest(plans, speeds)]
    ax.axvline(shared, color=INK, lw=1.5, zorder=0)
    ax.text(shared - 0.03, len(order) - 1, f"All proteins, {shared:.2f}×", ha="right")
    ax.scatter([], [], s=80, color=BLUE, label="Passes every metric")
    ax.scatter([], [], s=28, color=GREY, label="Passes one metric")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    ax.set_yticks(range(len(order)), [NAMES[p] for p in order])
    ax.set_ylim(-0.5, len(order) - 0.2)
    ax.set_xlim(1.7, 3.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fastest acceptable speedup (×)")
    ax.set_title("How much sharing each protein tolerates", loc="left")
    save(figure, "speedup-by-protein")


def closeness():
    found = defaultdict(dict)
    for row in table("similarity"):
        found[row["protein"], row["metric"]][float(row["sigma"])] = 100 * float(row["closer"])
    return {key: [values[level] for level in LEVELS] for key, values in found.items()}


def closeness_lines(found):
    figure, ax = plt.subplots(figsize=(7, 4.4))
    ends = []
    for protein, name in NAMES.items():
        y = found[protein, "rmsd"]
        ax.plot(range(5), y, color=COLOURS[protein], lw=2, marker="o", ms=6, mec="white")
        ends.append((y[-1], name))
    ends.sort()
    spots = [y for y, _ in ends]
    for i in range(1, len(spots)):
        spots[i] = max(spots[i], spots[i - 1] + 2.7)
    for spot, (_, name) in zip(spots, ends):
        ax.text(4.1, spot, name, va="center")
    ax.axhline(0, color=INK, lw=1, zorder=1)
    ax.set_xticks(range(5), [f"{level} Å" for level in LEVELS])
    ax.set_xlim(-0.15, 4.05)
    ax.set_xlabel("Noise level down to which two samples share steps")
    ax.set_ylabel("Closer in RMSD than independent samples (%)")
    ax.set_title("When sharing starts to make samples alike", loc="left")
    save(figure, "closeness-lines")


def closeness_heatmap(found):
    order = sorted(NAMES, key=lambda p: -found[p, "rmsd"][-1])
    shown = ("rmsd", "rg", "backbone", "sidechain")
    figure, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for ax, metric in zip(axes, shown):
        values = np.array([found[p, metric] for p in order])
        ax.imshow(np.clip(values, 0, None), cmap=RAMP, vmin=0, vmax=50, aspect="auto")
        for i, j in np.ndindex(values.shape):
            ink = "white" if values[i, j] > 22 else INK
            ax.text(
                j,
                i,
                f"{values[i, j] + 0:.0f}".replace("-0", "0"),
                ha="center",
                va="center",
                color=ink,
            )
        ax.set_xticks(range(5), LEVELS)
        ax.set_yticks(range(len(order)), [NAMES[p] for p in order])
        ax.set_xticks(np.arange(4) + 0.5, minor=True)
        ax.set_yticks(np.arange(len(order) - 1) + 0.5, minor=True)
        ax.grid(visible=False)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(METRICS[metric], loc="left")
    figure.supxlabel(
        "Noise level in Å down to which two samples share steps", color=MUTED, fontsize=9.5
    )
    figure.suptitle(
        "How much closer (%) two samples are when they share steps", x=0.01, ha="left", fontsize=11
    )
    figure.tight_layout()
    save(figure, "closeness-heatmap")


def cost_bars(plans, speeds):
    """Structures denoised in each noise band; the counts are the 200-step schedule's."""
    sigmas = np.array(edm_sample_schedule(200, device="cpu", rho=7).tolist()[:-1])
    edges = (np.inf, *LEVELS, -1)
    steps = [int(((sigmas <= a) & (sigmas > b)).sum()) for a, b in zip(edges, edges[1:])]
    best = fastest(plans, speeds)
    rows = {"Default sampler": (BATCH,) * 5, "Current default tree": CURRENT, "Best tree": best}
    figure, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True, sharey=True)
    for ax, (name, widths) in zip(axes, rows.items()):
        full, left = [*widths, BATCH], 0
        for count, width in zip(steps, full):
            ax.bar(left, BATCH, count, align="edge", color="#eeeeee", lw=0)
            ax.bar(left, width, count, align="edge", color=BLUE, lw=0)
            left += count
        total = sum(c * w for c, w in zip(steps, full))
        ax.set_title(
            f"{name}: {total:,} evaluations, {200 * BATCH / total:.2f}×", loc="left", fontsize=10
        )
        ax.set_yticks([0, 100, 200])
        ax.grid(visible=False)
    marks = [0, *np.cumsum(steps)]
    axes[-1].set_xticks(marks, ["2560", *map(str, LEVELS), "0"])
    axes[-1].set_xlim(0, 200)
    axes[-1].set_xlabel("Noise level in Å, spaced by denoising step")
    axes[1].set_ylabel("Trajectories running")
    figure.tight_layout()
    save(figure, "cost")


def rmsf_profiles():
    figure, axes = plt.subplots(1, 7, figsize=(14, 2.7))
    run, found = presented(), defaultdict(lambda: defaultdict(list))
    for row in table("rmsf"):
        if row["run"] == run and row["batch"] == "all":
            found[row["protein"]]["tree"].append(float(row["rmsf"]))
            found[row["protein"]]["default"].append(float(row["rmsf_default"]))
    singles = defaultdict(list)
    for row in table("ensembles"):
        if row["run"] == run and row["batch"] != "all":
            singles[row["protein"]].append(float(row["rmsf_pearson"]))
    for ax, (protein, name) in zip(axes, NAMES.items()):
        x = range(1, len(found[protein]["tree"]) + 1)
        ax.plot(x, found[protein]["default"], color=GREY, lw=4, solid_capstyle="round")
        ax.plot(x, found[protein]["tree"], color=BLUE, lw=1.5)
        ax.set_title(f"{name}\nr = {np.median(singles[protein]):.3f}", loc="left", fontsize=9.5)
        ax.set_ylim(0)
        ax.set_xlabel("Residue")
    axes[0].set_ylabel("RMSF (Å)")
    axes[0].plot([], [], color=GREY, lw=4, label="Default sampler")
    axes[0].plot([], [], color=BLUE, lw=1.5, label=f"Tree, {speed_of(run):.2f}×")
    note = "r: median over single batches of 200"
    axes[0].plot([], [], lw=0, label=note)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.25, -0.25), ncols=3)
    save(figure, "rmsf")


def ensembles():
    run, found = presented(), defaultdict(list)
    for row in table("structures"):
        if row["run"] in ("default", run):
            found[row["protein"], row["run"]].append(float(row["pc1"]))
    figure, axes = plt.subplots(2, 4, figsize=(12, 5))
    for ax, (protein, name) in zip(axes.flat, NAMES.items()):
        both = np.concatenate([found[protein, "default"], found[protein, run]])
        bins = np.linspace(*np.percentile(both, [0.5, 99.5]), 31)
        ax.hist(found[protein, "default"], bins, density=True, color="#d4d4d4", lw=0)
        ax.hist(found[protein, run], bins, density=True, histtype="step", color=BLUE, lw=1.8)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_yticks([])
        ax.grid(visible=False)
        ax.spines["left"].set_visible(False)
    legend = axes.flat[-1]
    legend.axis("off")
    legend.bar([0], [0], color="#d4d4d4", label="Default sampler")
    legend.plot([], [], color=BLUE, lw=1.8, label=f"Tree, {speed_of(run):.2f}×")
    legend.legend(frameon=False, loc="center left")
    figure.supxlabel("First principal component of the Cα distances (Å)", color=MUTED, fontsize=9.5)
    figure.tight_layout()
    save(figure, "ensembles")


def main():
    style = {"font.size": 9.5, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED}
    style |= {"text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED}
    style |= {"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11}
    style |= {"axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8}
    plt.rcParams.update(style | {"axes.axisbelow": True})
    plans, speeds = load_plans()
    pareto_proteins(plans, speeds)
    speedup_dots(plans, speeds)
    found = closeness()
    main_figure(plans, speeds)
    closeness_lines(found)
    rmsf_profiles()
    closeness_heatmap(found)
    cost_bars(plans, speeds)
    ensembles()


if __name__ == "__main__":
    main()
