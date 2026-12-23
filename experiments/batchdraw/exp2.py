"""Experiment 2: how few steps can we take, and at which rho?

    python exp2.py CACHE OUT [PROTEIN ...] [--energy]

Runs one ladder per schedule, so every schedule is combined with every tree. Use the same OUT as
experiment 1 to reuse its samples. Tables go to OUT/exp2/.
"""

from collections import defaultdict

import metrics
import sampling

SCHEDULES = [(200, 7), (100, 7), (64, 5), (64, 7), (48, 5), (48, 7), (32, 5), (32, 7)]
RUNS = [
    sampling.default(size=200, batches=8),
    *(sampling.ladder(steps, rho, batches=16) for steps, rho in SCHEDULES),
]


def main() -> None:
    args, tables = sampling.arguments(__doc__), defaultdict(list)
    lab = sampling.Lab(args.cache, args.out, args.chunk)
    for protein in args.proteins:
        lab.sample(protein, RUNS, energy=args.energy)
        if args.sample_only:
            continue
        metrics.score(protein, (lab.load(protein, run) for run in RUNS), tables)
        metrics.write(tables, args.out / "exp2")
    if not args.sample_only:
        metrics.summarise(tables)


if __name__ == "__main__":
    main()
