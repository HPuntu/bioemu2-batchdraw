"""Experiment 1, CPU part: python exp1_score.py OUT

Measures how alike samples are when they shared steps down to each ladder level, then predicts
the clumping of every tree by counting its pairs. Distances compare C-alpha distance matrices.
"""

import csv
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch
from exp1 import LADDER, RUNS

from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.tree import tree_widths

SIGMAS = edm_sample_schedule(200, device=torch.device("cpu")).tolist()[:-1]
SIZES = (50, 100, 200, 400)


def separation(widths):
    """Change of width (1, 2, ...) that separated each pair of samples; 0 if they never shared."""
    ancestor = np.arange(widths[-1])
    level = np.zeros((len(ancestor), len(ancestor)), int)
    for i in range(len(widths) - 2, -1, -1):
        if widths[i] < widths[i + 1]:
            ancestor = ancestor % widths[i]
            level[(ancestor[:, None] == ancestor) & (level == 0)] = i + 1
    np.fill_diagonal(level, 0)
    return level


def distances(a, b):
    return torch.cdist(torch.from_numpy(a), torch.from_numpy(b)).numpy()


def mean_within(d):
    return d.sum() / (len(d) * (len(d) - 1))


def score(folder, plans):
    features, seconds = {}, {}
    for name, (_, _, batches) in RUNS.items():
        files = [np.load(folder / f"{name}{index}.npz") for index in range(batches)]
        ca = np.stack([f["xyz"][:, f["alpha"]] for f in files]).astype(float)
        i, j = np.triu_indices(ca.shape[2], k=3)
        features[name] = np.linalg.norm(ca[:, :, i] - ca[:, :, j], axis=-1)
        seconds[name] = np.median([f["seconds"] for f in files])

    # Noise: how far one default batch lies from the others. It falls as 1 / batch size.
    pooled = np.concatenate(list(features["default"]))
    d, rng, values = distances(pooled, pooled), np.random.default_rng(0), []
    for _ in range(300):
        a, b = np.split(rng.permutation(len(d)), [200])
        inside = mean_within(d[np.ix_(a, a)]) + mean_within(d[np.ix_(b, b)])
        values.append(2 * d[np.ix_(a, b)].mean() - inside)
    noise = np.std(values) / (1 / 200 + 1 / (len(d) - 200))

    def between(x):  # different batches are independent
        return np.mean([distances(x[a], x[b]).mean() for a in range(len(x)) for b in range(a)])

    def clumping(x):  # in units of the noise of one batch of 200
        return (between(x) - np.mean([mean_within(distances(b, b)) for b in x])) * 200 / noise

    level = separation([*(width for _, width in LADDER), 400])
    inside = [distances(b, b) for b in features["ladder"]]
    apart = between(features["ladder"])
    closer = [0.0] + [apart - np.mean([w[level == k] for w in inside]) for k in range(1, 6)]
    # Sharing more steps can only make samples more alike; removes noise in the cautious direction.
    closer = np.maximum.accumulate(closer)

    print(f"\n{folder.name}: tree {seconds['default'] / seconds['tree']:.2f}x faster (measured)")
    controls = [clumping(features[name]) for name in ("default", "tree")]
    print("  measured clumping / noise: default {:.2f}, tree {:.2f}".format(*controls))
    curve = [f"{sigma:g} A {c / apart:.1%}" for (sigma, _), c in zip(LADDER, closer[1:])]
    print("  closer than unrelated samples, by separation level:", ", ".join(curve))
    return [
        sum(share * closer[k] for k, share in pairs.items()) * size / noise
        for size, _, pairs in plans
    ]


def main():
    out, plans = Path(sys.argv[1]), []
    for size in SIZES:  # every tree that changes width only at the ladder's levels
        options = [w for w in (4, 8, 16, 32, 80, 200) if w < size] + [size]
        for widths in combinations_with_replacement(options, len(LADDER)):
            k, counts = np.unique(separation([*widths, size]), return_counts=True)
            pairs = {int(a): count / (size * (size - 1)) for a, count in zip(k, counts) if a}
            plans.append((size, widths, pairs))

    folders = [p for p in sorted(out.iterdir()) if (p / "ladder7.npz").exists()]
    scores = np.array([score(folder, plans) for folder in folders])
    rows = []
    for (size, widths, _), column in zip(plans, scores.T):
        levels = tuple((sigma, width) for (sigma, _), width in zip(LADDER, widths))
        speedup = 200 * size / sum(tree_widths(SIGMAS, size, levels))
        row = {"batch_size": size, "levels": levels, "speedup": speedup, "worst": column.max()}
        rows.append(row | {folder.name: value for folder, value in zip(folders, column)})
    with (out / "exp1.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nFastest tree with clumping below the noise on every protein:")
    for size in SIZES:
        passing = [r for r in rows if r["batch_size"] == size and r["worst"] < 1]
        best = max(passing, key=lambda r: r["speedup"])
        print(f"  batch {size}: {best['speedup']:.2f}x  {best['levels']}")


if __name__ == "__main__":
    main()
