"""Experiment 3: which steps can we remove?

    python exp3.py CACHE OUT [PROTEIN ...]

Experiment 2 thinned the whole schedule evenly. Here the steps above 20 angstroms, from 20 to 1, and
below 1 are thinned separately, then together. The first three runs show which region causes the
error; the combined ones are candidates for a 5x speedup. Every run is a ladder, so its table
``frontier`` predicts every tree, and experiment 4 draws the best ones. Use the same OUT as
experiment 2 to reuse its default samples. Tables go to OUT/exp3/.
"""

from collections import defaultdict

import metrics
import sampling

# Steps above 20 angstroms, from 20 to 1, and below 1. The default has 119, 41 and 40.
SEPARATE = [(40, 41, 40), (119, 26, 40), (119, 41, 10)]
COMBINED = [
    (40, 26, 10),  # most steps between 20 and 1
    (40, 22, 14),  # moves four of them below 1
    (30, 22, 10),  # fewer steps, which leaves room for a wider tree at 5x
]
RUNS = [
    sampling.default(size=200, batches=16),
    *(sampling.thinned_ladder(*steps) for steps in SEPARATE + COMBINED),
]


def main() -> None:
    args, tables = sampling.arguments(__doc__), defaultdict(list)
    lab = sampling.Lab(args.cache, args.out, args.chunk)
    for protein in args.proteins:
        lab.sample(protein, RUNS, energy=args.energy)
        if args.sample_only:
            continue
        metrics.score(protein, (lab.load(protein, run) for run in RUNS), tables)
        metrics.write(tables, args.out / "exp3")
    if not args.sample_only:
        metrics.summarise(tables)


if __name__ == "__main__":
    main()
