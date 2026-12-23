"""Scores and result tables. Runs on a CPU.

Each metric turns a structure into numbers and compares batches by energy distance, in units of the
mean distance between two default samples. The error expected of one batch splits exactly in two:

    marginal   the samples follow a slightly wrong distribution (steps, rho, churn)
    clumping   the samples of a batch are too alike, because they shared early steps (widths)

``noise`` is how far a default batch of the same size strays by chance, and
``score = (marginal + clumping) / noise``. Below 1, the error is smaller than that chance variation.
``diversity`` is the mean distance between two samples of one batch; the default sampler has 1.

Clumping averages away when independent batches are pooled, but the marginal error does not, so it has
a limit of its own, ``MARGINAL_LIMIT``.
"""

import csv
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path

import mdtraj
import numpy as np
import torch
from sampling import LADDER, Run, Samples
from widths import SHAPES, staged_widths

from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.tree import tree_widths
from bioemu2.physicality import check_allatom_physicality

SIZES = (50, 100, 200)  # batch sizes to predict
WIDTHS = (1, 2, 4, 8, 16, 32, 80)  # widths to try at each ladder level
STARTS = (1, 2, 4, 8, 16, 32)  # first widths to try for each shape
MARGINAL_LIMIT = 0.2  # of the noise at batch 200, so hidden in up to 200 / 0.2 = 1,000 samples
Tables = dict[str, list[dict]]


# ---------------------------------------------------------------------------- structures to numbers


def describe(samples: Samples) -> dict[str, np.ndarray]:
    """Metrics by name, each with shape (batches, size, dimensions)."""
    trajectory = samples.trajectory
    alpha = 10.0 * trajectory.xyz[:, trajectory.topology.select("name CA")].astype(float)
    first, second = np.triu_indices(alpha.shape[1], k=3)
    phi_psi = [mdtraj.compute_phi(trajectory)[1], mdtraj.compute_psi(trajectory)[1]]
    centred = alpha - alpha.mean(1, keepdims=True)
    metrics = {
        "rmsd": centred.reshape(len(alpha), -1),
        "distances": np.linalg.norm(alpha[:, first] - alpha[:, second], axis=-1),
        "rg": np.sqrt((centred**2).sum(-1).mean(-1))[:, None],
        "backbone": circular(np.concatenate(phi_psi, axis=1)),
        "sidechain": circular(mdtraj.compute_chi1(trajectory)[1]),
    }
    if samples.energy is not None:
        metrics["energy"] = samples.energy.astype(float)
    shape = (samples.run.batches, samples.run.size, -1)
    return {name: x.reshape(shape) for name, x in metrics.items() if x.size}


def circular(angles: np.ndarray) -> np.ndarray:
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(float)


def principal_axes(distances: np.ndarray, count: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Mean and leading axes of the C-alpha distances of the default samples."""
    flat = np.concatenate(list(distances))
    return flat.mean(0), np.linalg.svd(flat - flat.mean(0), full_matrices=False)[2][:count]


def geometry(samples: Samples) -> dict[str, np.ndarray]:
    """BioEmu2's own checks, each with shape (batches, size).

    ``clashes`` counts pairs of side-chain atoms of different residues closer than 2 angstroms, and
    ``overlaps`` pairs of any atoms closer than 1. A valid structure may have up to 10 and 5.
    """
    valid, counts, _ = check_allatom_physicality(samples.trajectory, mode="high_quality")
    found = {
        "valid": valid.astype(int),
        "clashes": counts["same_chain_residue_clashes"] + counts["cross_chain_residue_clashes"],
        "overlaps": counts["within_residue_clashes"],
    }
    return {name: x.reshape(samples.run.batches, samples.run.size) for name, x in found.items()}


def rmsf(alpha: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Fluctuation of each residue about the mean structure; ``alpha`` is (samples, 3 * residues)."""
    trajectory = mdtraj.Trajectory(alpha.reshape(len(alpha), -1, 3), None)
    mean = trajectory[0]
    for _ in range(rounds):
        trajectory.superpose(mean)
        mean = mdtraj.Trajectory(trajectory.xyz.mean(0), None)
    return np.sqrt(((trajectory.xyz - mean.xyz) ** 2).sum(-1).mean(0))


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------------- comparing batches


def pair_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return torch.cdist(torch.from_numpy(a), torch.from_numpy(b)).numpy()


def pair_rmsds(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """C-alpha RMSD after superposing each pair."""
    first, second = (mdtraj.Trajectory(x.reshape(len(x), -1, 3), None) for x in (a, b))
    first.center_coordinates()
    second.center_coordinates()
    columns = [mdtraj.rmsd(first, second, i, precentered=True) for i in range(len(b))]
    return np.stack(columns, axis=1).astype(float)


def distance_for(metric: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    return pair_rmsds if metric == "rmsd" else pair_distances


def mean_within(d: np.ndarray) -> float:
    return d.sum() / (len(d) * (len(d) - 1))


class Reference:
    """Default samples of one metric, against which other runs are measured."""

    def __init__(self, metric: str, x: np.ndarray, draws: int = 300) -> None:
        self.distance = distance_for(metric)
        self.x, size = np.concatenate(list(x)), x.shape[1]
        d, rng, values = self.distance(self.x, self.x), np.random.default_rng(0), []
        self.unit = mean_within(d)
        total, rest = d.sum(), len(d) - size
        for _ in range(draws):
            a = rng.permutation(len(d))[:size]
            within = d[np.ix_(a, a)].sum()
            across = d[a].sum() - within
            others = total - within - 2 * across
            inside = within / (size * (size - 1)) + others / (rest * (rest - 1))
            values.append(2 * across / (size * rest) - inside)
        self._noise = np.std(values) / self.unit / (1 / size + 1 / (len(d) - size))

    def noise(self, size: int) -> float:
        return self._noise / size


class Comparison:
    """One run against the reference, for one metric."""

    def __init__(self, x: np.ndarray, reference: Reference, is_reference: bool = False) -> None:
        batches, unit, distance = len(x), reference.unit, reference.distance
        self.within = [distance(b, b) / unit for b in x]
        # Samples of different batches are independent.
        pairs = np.full((batches, batches), np.nan)
        for a in range(batches):
            for b in range(a):
                pairs[a, b] = distance(x[a], x[b]).mean() / unit
        self.between = np.nanmean(pairs)
        self.marginal = 0.0
        if not is_reference:
            cross = np.mean([distance(b, reference.x).mean() / unit for b in x])
            self.marginal = 2 * cross - self.between - 1.0
        inside = np.array([mean_within(d) for d in self.within])
        self.clumping = self.between - inside.mean()
        # Jackknife standard error: recompute the clumping with each batch left out in turn.
        self.clumping_error = float("nan")
        if batches > 2:
            kept = [np.delete(np.arange(batches), i) for i in range(batches)]
            values = [np.nanmean(pairs[np.ix_(k, k)]) - inside[k].mean() for k in kept]
            self.clumping_error = float(np.std(values) * np.sqrt(batches - 1))

    def similarity(self, level: np.ndarray) -> dict[int, float]:
        """How much closer pairs are than independent ones, by the level where they separated."""
        present = [int(k) for k in np.unique(level) if k]
        return {
            k: float(self.between - np.mean([d[level == k] for d in self.within])) for k in present
        }


# -------------------------------------------------------------------------------------------- trees


def separation(widths: Sequence[int]) -> np.ndarray:
    """Change of width (1, 2, ...) that separated each pair of samples; 0 if they never shared."""
    ancestor = np.arange(widths[-1])
    level = np.zeros((len(ancestor), len(ancestor)), int)
    for i in range(len(widths) - 2, -1, -1):
        if widths[i] < widths[i + 1]:
            ancestor = ancestor % widths[i]
            level[(ancestor[:, None] == ancestor) & (level == 0)] = i + 1
    np.fill_diagonal(level, 0)
    return level


@cache
def trees() -> list[tuple[int, str, tuple[int, ...], dict[int, float]]]:
    """Trees that change width only at ladder levels, with their share of pairs per level.

    Shape "grid" is every non-decreasing choice from ``WIDTHS``; the others follow a formula.
    """
    found = []
    for size in SIZES:
        options = [width for width in WIDTHS if width < size] + [size]
        stages = len(LADDER)
        plans = [("grid", x) for x in combinations_with_replacement(options, stages)]
        plans += [(s, staged_widths(s, first, size, stages)) for s in SHAPES for first in STARTS]
        for shape, widths in plans:
            levels, counts = np.unique(separation([*widths, size]), return_counts=True)
            shares = {int(k): c / (size * (size - 1)) for k, c in zip(levels, counts) if k}
            found.append((size, shape, widths, shares))
    return found


@cache
def speedup(steps: int, rho: int, size: int, levels: tuple[tuple[float, int], ...]) -> float:
    """Structures denoised by the default sampler, relative to this tree."""
    sigmas = edm_sample_schedule(steps, device=torch.device("cpu"), rho=rho).tolist()[:-1]
    return 200 * size / sum(tree_widths(sigmas, size, levels))


# ------------------------------------------------------------------------------------ result tables


def score(protein: str, runs: Iterable[Samples], tables: Tables) -> None:
    """Add one protein to the result tables. The first run must be the default sampler."""
    references: dict[str, Reference] = {}
    for samples in runs:
        metrics, first = describe(samples), not references
        if first:
            mean, axes = principal_axes(metrics["distances"])
        metrics["pca"] = (metrics["distances"] - mean) @ axes.T
        if first:
            references = {name: Reference(name, x) for name, x in metrics.items()}
        run = samples.run
        key = {"protein": protein, "run": run.name.strip("-"), "steps": run.steps, "rho": run.rho}
        key |= {"gamma_0": run.gamma_0}
        checks = geometry(samples)
        for batch in range(run.batches):
            row = {"batch": batch, "size": run.size, "seconds": samples.seconds[batch]}
            tables["batches"].append(key | row | {k: v[batch].mean() for k, v in checks.items()})
            for i in range(run.size):
                row = {"batch": batch, "sample": i} | {k: v[batch, i] for k, v in checks.items()}
                row |= {"rg": metrics["rg"][batch, i, 0]}
                row |= {"pc1": metrics["pca"][batch, i, 0], "pc2": metrics["pca"][batch, i, 1]}
                row |= {"energy": metrics["energy"][batch, i, 0] if "energy" in metrics else ""}
                tables["structures"].append(key | row)
        flexibility(key, metrics["rmsd"], references["rmsd"], run, first, tables)
        for name in [name for name in references if name in metrics]:
            compared = Comparison(metrics[name], references[name], is_reference=first)
            row = {"size": run.size, "metric": name}
            tables["errors"].append(key | row | errors(compared, references[name], run.size))
            if run.levels == LADDER:
                predict(key | {"metric": name}, compared, references[name], samples, tables)


def flexibility(
    key: dict, alpha: np.ndarray, reference: Reference, run: Run, is_default: bool, tables: Tables
) -> None:
    """Compare RMSF profiles and mean pairwise RMSD with the default sampler's.

    Batches are compared one by one, because sharing shows only within a batch. Batch "all" pools
    them, which shows the effect of the schedule. A ladder shares far more than a real tree, so only
    its pooled row is kept. Default batches are compared with the other default batches.
    """
    groups: list[tuple[int | str, np.ndarray, np.ndarray]] = []
    if run.levels != LADDER:
        for i in range(run.batches):
            others = np.concatenate(list(np.delete(alpha, i, 0))) if is_default else reference.x
            groups.append((i, alpha[i], others))
    if not is_default:
        groups.append(("all", np.concatenate(list(alpha)), reference.x))
    for batch, x, others in groups:
        found, expected = rmsf(x), rmsf(others)
        row = {"batch": batch, "samples": len(x), "rmsf_pearson": pearson(found, expected)}
        row |= {"rmsf_rmse": float(np.sqrt(((found - expected) ** 2).mean()))}
        row |= {"rmsf_ratio": found.mean() / expected.mean()}
        spread = mean_within(pair_rmsds(x, x))
        row |= {"rmsd": spread, "rmsd_default": reference.unit}
        tables["ensembles"].append(key | row | {"rmsd_ratio": spread / reference.unit})
        for residue, (value, target) in enumerate(zip(found, expected), start=1):
            row = {"batch": batch, "residue": residue, "rmsf": value, "rmsf_default": target}
            tables["rmsf"].append(key | row)


def correlations(tables: Tables, fewest: int = 3) -> list[dict]:
    """Pearson correlations with the default sampler across proteins, for each run and batch."""
    rows = []
    for run, batch in dict.fromkeys((row["run"], row["batch"]) for row in tables["ensembles"]):
        ensembles, residues = (
            [row for row in tables[name] if (row["run"], row["batch"]) == (run, batch)]
            for name in ("ensembles", "rmsf")
        )
        if len(ensembles) < fewest:
            continue
        row = {"run": run, "batch": batch, "proteins": len(ensembles)}
        row["rmsd_pearson"] = pearson(*zip(*((e["rmsd"], e["rmsd_default"]) for e in ensembles)))
        row["rmsf_pearson"] = pearson(*zip(*((r["rmsf"], r["rmsf_default"]) for r in residues)))
        row["rmsf_pearson_median"] = float(np.median([e["rmsf_pearson"] for e in ensembles]))
        rows.append(row)
    return rows


def errors(compared: Comparison, reference: Reference, size: int) -> dict[str, float]:
    marginal, clumping, noise = compared.marginal, compared.clumping, reference.noise(size)
    total = (marginal + clumping) / noise
    row = {"diversity": compared.between - clumping, "marginal": marginal, "clumping": clumping}
    return row | {"noise": noise, "score": total, "clumping_error": compared.clumping_error}


def predict(
    key: dict, compared: Comparison, reference: Reference, samples: Samples, tables: Tables
) -> None:
    """Predict every tree with this ladder's schedule by counting pairs."""
    run = samples.run
    closer = compared.similarity(separation([*(width for _, width in LADDER), run.size]))
    # Sharing more steps can only make samples more alike; removes noise in the cautious direction.
    smooth = dict(zip(closer, np.maximum.accumulate([0.0, *closer.values()])[1:]))
    for k, value in closer.items():
        row = {"sigma": LADDER[k - 1][0], "closer": value, "closer_monotone": smooth[k]}
        tables["similarity"].append(key | row)
    # Sharing steps never changes the distribution of a single sample, so with the default schedule
    # the marginal error is zero; the measured value, in the errors table, is only a control.
    marginal = 0.0 if run.default_schedule else compared.marginal
    between = 1.0 if run.default_schedule else compared.between
    for size, shape, widths, shares in trees():
        levels = tuple((sigma, width) for (sigma, _), width in zip(LADDER, widths))
        clumping = sum(share * smooth[k] for k, share in shares.items())
        noise = reference.noise(size)
        row = {"size": size, "shape": shape} | {
            f"width_{sigma:g}": width for sigma, width in levels
        }
        row |= {"speedup": speedup(run.steps, run.rho, size, levels)}
        row |= {"diversity": between - clumping}
        row |= {"marginal": marginal, "clumping": clumping, "noise": noise}
        row |= {"score": (marginal + clumping) / noise}
        tables["frontier"].append(key | row)


def write(tables: Tables, folder: Path) -> None:
    """One tidy CSV per table."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (tables | {"correlations": correlations(tables)}).items():
        if not rows:
            continue
        with (folder / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()}
                )


def marginals(tables: Tables) -> set[str]:
    """Print the marginal error of each schedule, and return the schedules that exceed the limit.

    The limit applies to each metric averaged over proteins: single values are too noisy, with a
    standard deviation of about 0.1 even for a perfect schedule. The default schedule has no marginal
    error, so its measured value shows the noise.
    """
    exact = {row["run"] for row in tables["frontier"] if row["marginal"] == 0.0}
    ladders = dict.fromkeys(row["run"] for row in tables["frontier"])
    biased = set()
    print(f"\nMarginal error over noise at batch 200; limit {MARGINAL_LIMIT:g} on the protein mean")
    print(f"{'run':<34}{'worst mean':>12}{'worst single':>14}")
    for run in ladders:
        values = defaultdict(list)
        for row in tables["errors"]:
            if row["run"] == run:
                values[row["metric"]].append(row["marginal"] / row["noise"])
        mean = max(np.mean(x) for x in values.values())
        single = max(max(x) for x in values.values())
        if run not in exact and mean > MARGINAL_LIMIT:
            biased.add(run)
        note = "exact, shows noise" if run in exact else "too large" if run in biased else "ok"
        print(f"{run:<34}{mean:>12.3f}{single:>14.3f}  {note}")
    return biased


def summarise(tables: Tables, limit: float = 1.0) -> None:
    """Print the fastest tree whose worst score over all metrics and proteins is below ``limit``.

    Its schedule must also keep the marginal error below ``MARGINAL_LIMIT``.
    """
    print("\nMeasured, averaged over batches and proteins (ladders: pooled batches)")
    print(
        f"{'run':<34}{'valid':>8}{'clashes':>9}{'RMSD ratio':>12}{'RMSF ratio':>12}{'RMSF r':>8}{'RMSF RMSE':>11}"
    )
    for run in dict.fromkeys(row["run"] for row in tables["batches"]):
        checks = [row for row in tables["batches"] if row["run"] == run]
        found = [row for row in tables["ensembles"] if row["run"] == run]
        found = [row for row in found if row["batch"] != "all"] or found
        valid, clashes = (np.mean([row[name] for row in checks]) for name in ("valid", "clashes"))
        spread, flex, r, rmse = (
            np.mean([row[name] for row in found])
            for name in ("rmsd_ratio", "rmsf_ratio", "rmsf_pearson", "rmsf_rmse")
        )
        print(
            f"{run:<34}{valid:>8.1%}{clashes:>9.2f}{spread:>12.3f}{flex:>12.3f}{r:>8.3f}{rmse:>11.3f}"
        )

    biased = marginals(tables)
    worst: dict[tuple, float] = defaultdict(lambda: -np.inf)
    speeds = {}
    for row in tables["frontier"]:
        widths = tuple(value for name, value in row.items() if name.startswith("width_"))
        plan = (row["size"], row["run"], row["shape"], widths)
        worst[plan], speeds[plan] = max(worst[plan], row["score"]), row["speedup"]
    print(f"\nFastest setting with every score below {limit:g}")
    print("widths are above", ", ".join(f"{sigma:g}" for sigma, _ in LADDER), "angstroms")
    for size in SIZES:
        passing = [p for p in worst if p[0] == size and p[1] not in biased and worst[p] < limit]
        if not passing:
            print(f"  batch {size}: none")
            continue
        best = max(passing, key=lambda plan: speeds[plan])
        _, run, shape, widths = best
        print(f"  batch {size}: {speeds[best]:.2f}x  {run}, {shape} {widths}")
