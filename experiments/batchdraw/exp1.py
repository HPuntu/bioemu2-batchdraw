"""Experiment 1: how much does the tree alone save, and which widths are safe?

    python exp1.py CACHE OUT [PROTEIN ...] [--energy]

Keeps the default schedule (200 steps, rho 7), so any error comes from sharing steps.
Tables go to OUT/exp1/.
"""

from collections import defaultdict

import metrics
import sampling

RUNS = [
    sampling.default(size=200, batches=4),
    sampling.tree("tree", size=200, batches=4),
    sampling.ladder(batches=16),
]


def main() -> None:
    args, tables = sampling.arguments(__doc__), defaultdict(list)
    lab = sampling.Lab(args.cache, args.out, args.chunk)
    for protein in args.proteins:
        lab.sample(protein, RUNS, energy=args.energy)
        if args.sample_only:
            continue
        metrics.score(protein, (lab.load(protein, run) for run in RUNS), tables)
        metrics.write(tables, args.out / "exp1")
    if not args.sample_only:
        metrics.summarise(tables)


if __name__ == "__main__":
    main()
