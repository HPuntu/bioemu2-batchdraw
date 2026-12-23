"""Experiment 2: how few steps can we take, at which rho, and with how much churn?

    python exp2.py CACHE OUT [PROTEIN ...] [--energy]

Runs one ladder per setting, so every setting is combined with every tree. Use the same OUT as
experiment 1 to reuse its samples, but not while it is still sampling. Tables go to OUT/exp2/.
"""

from collections import defaultdict

import metrics
import sampling

SCHEDULES = [(200, 7), (100, 7), (64, 7), (64, 5), (48, 5), (32, 5)]  # default churn, gamma_0 0.8
LOW_CHURN = [(64, 5), (48, 5), (32, 5)]  # gamma_0 0.4
RUNS = [
    sampling.default(size=200, batches=16),
    *(sampling.ladder(steps, rho, batches=16) for steps, rho in SCHEDULES),
    *(sampling.ladder(steps, rho, batches=16, gamma_0=0.4) for steps, rho in LOW_CHURN),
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
