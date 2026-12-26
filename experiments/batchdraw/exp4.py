"""Experiment 4: which tree is most accurate at a 5x speedup?

    python exp4.py CACHE OUT [PROTEIN ...]

Experiment 3 predicts the error of every tree on every schedule. This picks its best two schedules
and, for each, the trees that lose least diversity at 5x and at 4.5x, then draws them directly. The
new samples are independent of the ones used to choose. The 2.16x tree of experiment 1 is scored
alongside as the accuracy to match. Needs the tables in OUT/exp3/. Tables go to OUT/exp4/.
"""

import csv
from collections import defaultdict
from itertools import combinations_with_replacement
from pathlib import Path

import exp1
import metrics
import numpy as np
import sampling
from exp3 import COMBINED

TARGETS = (5.0, 4.5)
SCHEDULES = 2
SIZE = 200
# Never fewer than 8 trajectories: closeness is only measured to about 0.5%, so a narrower tree could
# lose more diversity than the noise without the ladder showing it.
WIDTHS = (8, 12, 16, 24, 32, 48, 64, 100, 150, 200)


def read(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} is missing: score experiment 3 first.")
    with path.open() as handle:
        return list(csv.DictReader(handle))


def candidates() -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Trees that widen at the ladder's noise levels, with their share of pairs per level."""
    trees = list(combinations_with_replacement(WIDTHS, len(sampling.LADDER)))
    shares = np.zeros((len(trees), len(sampling.LADDER)))
    for row, widths in zip(shares, trees):
        levels, counts = np.unique(metrics.separation([*widths, SIZE]), return_counts=True)
        for level, count in zip(levels, counts):
            if level:
                row[level - 1] = count / (SIZE * (SIZE - 1))
    return trees, shares


def plan(folder: Path) -> list[sampling.Run]:
    """The trees to draw, chosen from the tables of experiment 3."""
    errors, similarity = read(folder / "errors.csv"), read(folder / "similarity.csv")
    if missing := set(sampling.PROTEINS) - {row["protein"] for row in errors}:
        raise SystemExit(f"Experiment 3 has no scores yet for {', '.join(sorted(missing))}.")
    trees, shares = candidates()
    options = []
    for steps in COMBINED:
        ladder = sampling.thinned_ladder(*steps).name.strip("-")
        rows = [row for row in errors if row["run"] == ladder]
        noise = {(row["protein"], row["metric"]): float(row["noise"]) for row in rows}
        marginal = np.array([float(row["marginal"]) / float(row["noise"]) for row in rows])
        closer = {
            (row["protein"], row["metric"], float(row["sigma"])): float(row["closer_monotone"])
            for row in similarity
            if row["run"] == ladder
        }
        # Clumping over noise for each tree (rows) and each protein and metric (columns).
        levels = [sigma for sigma, _ in sampling.LADDER]
        clumping = shares @ np.array([[closer[*k, s] / noise[k] for k in noise] for s in levels])
        sigmas = sampling.thinned(*steps)
        speeds = np.array(
            [metrics.speedup(sigmas, SIZE, tuple(zip(levels, widths))) for widths in trees]
        )
        chosen = []
        for target in TARGETS:
            fast = np.flatnonzero(speeds >= target)
            if len(fast):
                best = min(fast, key=lambda i: (clumping[i].max(), clumping[i].mean()))
                chosen.append(best)
        if len(chosen) < len(TARGETS):
            continue
        # Averaged over proteins, because single marginal errors are noisy; worst metric counts.
        names = [metric for _, metric in noise]
        total = marginal + clumping[chosen[0]]
        error = max(total[[name == m for name in names]].mean() for m in set(names))
        options.append((error, steps, sigmas, chosen))
        for i in chosen:
            print(
                f"{'+'.join(map(str, steps)):<10} {speeds[i]:.2f}x {trees[i]}"
                f"  worst clumping {clumping[i].max():.2f}, worst mean marginal "
                f"{max(marginal[[name == m for name in names]].mean() for m in set(names)):.2f}"
            )
    runs = {}
    for _, steps, sigmas, chosen in sorted(options, key=lambda option: option[0])[:SCHEDULES]:
        for i in chosen:
            name = "-".join(map(str, ("thinned", *steps, "tree", *trees[i], "")))
            levels = tuple((sigma, width) for (sigma, _), width in zip(sampling.LADDER, trees[i]))
            runs[name] = sampling.tree(name, size=SIZE, batches=16, levels=levels, sigmas=sigmas)
    print("Drawing", *runs, sep="\n  ", flush=True)
    return list(runs.values())


def compare(runs: list[sampling.Run], tables: metrics.Tables) -> None:
    """Fill and print the table ``trees``: speedup and measured error of each drawn tree.

    Errors are over noise at batch 200. ``mean`` columns average over proteins and give the worst
    metric; the 2.16x tree has no true marginal error, so its value there shows the noise.
    """
    print(f"\n{'run':<42}{'speedup':>8}{'marginal':>10}{'total':>7}{'worst':>7}  worst case")
    for run in runs[1:]:
        name = run.name.strip("-")
        rows = [row for row in tables["errors"] if row["run"] == name]
        means = {"marginal": defaultdict(list), "score": defaultdict(list)}
        for row in rows:
            means["marginal"][row["metric"]].append(row["marginal"] / row["noise"])
            means["score"][row["metric"]].append(row["score"])
        marginal, total = (
            max(np.mean(x) for x in means[k].values()) for k in ("marginal", "score")
        )
        worst = max(rows, key=lambda row: row["score"])
        found = {"run": name, "speedup": metrics.speedup(run.sigmas, run.size, run.levels)}
        found |= {"mean_marginal": marginal, "mean_score": total, "worst_score": worst["score"]}
        found |= {"worst_protein": worst["protein"], "worst_metric": worst["metric"]}
        tables["trees"].append(found)
        print(
            f"{name:<42}{found['speedup']:>7.2f}x{marginal:>10.2f}{total:>7.2f}"
            f"{worst['score']:>7.2f}  {worst['protein']}, {worst['metric']}"
        )


def main() -> None:
    args, tables = sampling.arguments(__doc__), defaultdict(list)
    runs = [
        sampling.default(size=SIZE, batches=16),
        exp1.drawn(8, 16, 80, batches=16),
        *plan(args.out / "exp3"),
    ]
    lab = sampling.Lab(args.cache, args.out, args.chunk)
    for protein in args.proteins:
        lab.sample(protein, runs, energy=args.energy)
        if args.sample_only:
            continue
        metrics.score(protein, (lab.load(protein, run) for run in runs), tables)
        metrics.write(tables, args.out / "exp4")
    if not args.sample_only:
        metrics.measured(tables)
        compare(runs, tables)
        metrics.write(tables, args.out / "exp4")


if __name__ == "__main__":
    main()
