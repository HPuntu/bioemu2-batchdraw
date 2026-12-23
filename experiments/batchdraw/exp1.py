"""Experiment 1: how much does the tree alone save, and which widths are safe?

    python exp1.py CACHE OUT [PROTEIN ...] [--energy]

Keeps the default schedule (200 steps, rho 7), so any error comes from sharing steps.
Tables go to OUT/exp1/.
"""

import dataclasses
from collections import defaultdict

import metrics
import sampling


def drawn(*widths: int, batches: int) -> sampling.Run:
    """A tree with these widths above the ladder's noise levels, and all samples below them."""
    levels = tuple((sigma, width) for (sigma, _), width in zip(sampling.LADDER, widths))
    name = "-".join(map(str, ("tree", *widths)))
    return sampling.tree(f"{name}-", levels=levels, batches=batches)


RUNS = [
    sampling.default(size=200, batches=4),
    sampling.tree("tree", size=200, batches=4),
    sampling.ladder(batches=16),
    # The fastest acceptable tree predicted from the ladder, drawn directly to confirm it.
    drawn(8, 16, 80, batches=16),
    # The default again, to compare times on the same GPU as the tree above.
    dataclasses.replace(sampling.default(size=200, batches=2), name="default-timed-"),
    # Trees predicted to share too much, to see what fails first.
    drawn(8, 8, 80, 80, batches=4),
    drawn(1, 1, 16, 32, 32, batches=4),
    drawn(1, 1, 4, 4, 8, batches=4),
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
