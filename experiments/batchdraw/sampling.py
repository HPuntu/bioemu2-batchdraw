"""Everything that touches BioEmu2 and the GPU: draw batches, save them, load them back.

Each batch is saved as OUT/<protein>/<run><index>.npz. Finished batches are never redrawn, and the
network is only loaded when something is missing, so scoring alone needs no GPU.
"""

import argparse
import json
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mdtraj
import numpy as np
import torch

from bioemu2 import EDMSampler, Protein, System, load_model
from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.rigid_align import weighted_rigid_align
from bioemu2.denoising.samplers import BatchDrawTreeSampler, Sampler
from bioemu2.structure.preparation import prepare_sampling_inputs
from bioemu2.trajectory_io import coords_angstrom_to_trajectory

PROTEINS = ("trpcage", "bba", "villin_hp35", "gb1", "ubiquitin", "calmodulin", "t4_lysozyme")

# (noise level in angstroms, width above it). Roughly doubles, so a batch of 200 contains pairs of
# samples that separated at every level.
LADDER = ((100.0, 6), (50.0, 12), (20.0, 25), (10.0, 50), (5.0, 100))

REGIONS = (119, 41, 40)  # default steps above 20 angstroms, from 20 to 1, and below 1


def default_sigmas(steps: int = 200, rho: int = 7) -> tuple[float, ...]:
    """Noise levels of BioEmu2's own schedule, in angstroms, ending in 0."""
    return tuple(edm_sample_schedule(steps, device=torch.device("cpu"), rho=rho).tolist())


def thinned(*steps: int) -> tuple[float, ...]:
    """The default noise levels with only this many steps in each of ``REGIONS``.

    The regions keep their borders, and the steps inside one stay spaced like the default ones.
    """
    top, bottom = (sigma ** (1 / 7) for sigma in (default_sigmas()[0], default_sigmas()[-2]))
    borders = np.cumsum([0, *REGIONS])
    index = [
        np.linspace(start, end, count, endpoint=False)
        for start, end, count in zip(borders[:2], borders[1:3], steps[:2])
    ]
    # The very last step goes from the lowest noise level to 0.
    index.append(np.linspace(borders[2], borders[3] - 1, steps[2]))
    sigmas = (top + np.concatenate(index) / (borders[3] - 1) * (bottom - top)) ** 7
    return (*sigmas.tolist(), 0.0)


@dataclass(frozen=True)
class Run:
    """One sampler setting: ``batches`` independent batches of ``size`` structures."""

    name: str
    sampler: Sampler
    size: int
    batches: int
    steps: int = 200
    rho: int = 7
    levels: tuple[tuple[float, int], ...] = ()

    @property
    def default_schedule(self) -> bool:
        """Whether each single sample follows exactly the default sampler's distribution."""
        step_scale = getattr(self.sampler, "step_scale", 1.0)
        custom = getattr(self.sampler, "sigmas", None) is not None
        return not custom and (self.steps, self.rho, self.gamma_0, step_scale) == (200, 7, 0.8, 1.0)

    @property
    def sigmas(self) -> tuple[float, ...]:
        """Noise levels of this run, in angstroms, ending in 0."""
        return getattr(self.sampler, "sigmas", None) or default_sigmas(self.steps, self.rho)

    @property
    def gamma_0(self) -> float:
        """Churn: each step first raises the noise level by this fraction."""
        return getattr(self.sampler, "gamma_0", 0.8)


def default(size: int = 200, batches: int = 4) -> Run:
    """BioEmu2's own sampler: 200 steps at rho 7, no sharing."""
    return Run("default", EDMSampler(), size, batches)


def tree(
    name: str, steps: int = 200, rho: int = 7, size: int = 200, batches: int = 4, **knobs: Any
):
    """A tree sampler. ``knobs`` are ``levels``, ``gamma_0``, ``step_scale`` and ``sigmas``.

    ``sigmas`` replaces the schedule given by ``steps`` and ``rho``.
    """
    if knobs.get("sigmas"):
        steps = len(knobs["sigmas"]) - 1
    sampler = BatchDrawTreeSampler(num_steps=steps, rho=rho, **knobs)
    return Run(name, sampler, size, batches, steps, rho, sampler.levels)


def ladder(steps: int = 200, rho: int = 7, batches: int = 16, **knobs: Any) -> Run:
    """The tree from which every other tree with this schedule is predicted."""
    span = f"{LADDER[0][0]:g}to{LADDER[-1][0]:g}"
    name = "-".join(
        ["ladder", span, *map(str, (steps, rho, *(f"{k}={v}" for k, v in knobs.items())))]
    )
    return tree(f"{name}-", steps, rho, 2 * LADDER[-1][1], batches, levels=LADDER, **knobs)


def thinned_ladder(*steps: int, batches: int = 16) -> Run:
    """The ladder on a ``thinned`` schedule."""
    name = "-".join(map(str, ("ladder", "thinned", *steps)))
    size = 2 * LADDER[-1][1]
    return tree(f"{name}-", size=size, batches=batches, levels=LADDER, sigmas=thinned(*steps))


@dataclass
class Samples:
    """All batches of one run. ``energy`` has shape (batches, size)."""

    run: Run
    trajectory: mdtraj.Trajectory  # batches one after another
    seconds: np.ndarray
    energy: np.ndarray | None


class Lab:
    """Draws and loads the samples of an experiment."""

    def __init__(self, cache: Path, out: Path, chunk: int = 100) -> None:
        self.cache, self.out, self.chunk = cache, out, chunk

    @cached_property
    def model(self) -> Any:
        return load_model()

    def system(self, protein: str) -> System:
        meta = json.loads((self.cache / protein / "meta.json").read_text())
        return System([Protein(sequence=meta["sequence"], asym_ids=["A"])])

    def path(self, protein: str, run: Run, index: int) -> Path:
        return self.out / protein / f"{run.name}{index}.npz"

    def denoise(self, *, coords: torch.Tensor, sigmas: torch.Tensor, **inputs: Any) -> Any:
        """The network, called on at most ``chunk`` structures at a time."""
        chunks = zip(coords.split(self.chunk), sigmas.split(self.chunk))
        parts = [self.model.denoise(coords=x, sigmas=s, **inputs) for x, s in chunks]
        return SimpleNamespace(denoised_coords=torch.cat([p.denoised_coords for p in parts]))

    @torch.no_grad()
    def sample(self, protein: str, runs: Sequence[Run], energy: bool = False) -> None:
        """Draw every missing batch, and its network energies if asked for."""
        paths = [(run, self.path(protein, run, i)) for run in runs for i in range(run.batches)]
        if all(p.exists() and (not energy or energy_path(p).exists()) for _, p in paths):
            return
        device = self.model.device
        topology, batch = prepare_sampling_inputs(self.system(protein), device=device)
        embeddings = TrunkEmbeddings.load(self.cache / protein / "emb.pt", device)
        network = SimpleNamespace(
            denoise=self.denoise,
            edm_schedule=self.model.edm_schedule,
            compute_static_context=self.model.compute_static_context,
        )
        for run, path in paths:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(zlib.crc32(path.stem.encode()))
                start = time.time()
                coords = run.sampler(
                    batch=batch,
                    score_model=network,
                    trunk_embeddings=embeddings,
                    batch_size=run.size,
                ).coords[:, : topology.n_atoms]
                xyz = (coords - coords.mean(1, keepdim=True)).cpu().numpy()
                seconds = time.time() - start
                save(path, xyz=xyz, seconds=seconds)
                print(f"{path}  {seconds:.0f}s", flush=True)
            if energy and not energy_path(path).exists():
                xyz = torch.from_numpy(np.load(path)["xyz"]).to(device)
                save(energy_path(path), energy=self.energy(xyz, batch, embeddings).cpu().numpy())

    def energy(
        self,
        xyz: torch.Tensor,
        batch: Any,
        embeddings: TrunkEmbeddings,
        sigmas: tuple[float, float, int] = (1.0, 1000.0, 16),
    ) -> torch.Tensor:
        """The network's own -log p of each structure, up to a constant for each protein.

        Integrates the denoising error over noise levels ``(lowest, highest, count)``, at a cost of
        two network calls per level. All structures see the same noise, so differences are reliable.
        """
        coords = xyz.new_zeros(len(xyz), batch.atom_mask.shape[1], 3)
        coords[:, : xyz.shape[1]] = xyz
        mask = batch.atom_mask.expand(len(xyz), -1).float()
        context = self.model.compute_static_context(batch, embeddings, 1)
        low, high, count = sigmas
        grid, errors = torch.linspace(np.log(low), np.log(high), count), []
        for index, sigma in enumerate(grid.exp().tolist()):
            generator = torch.Generator().manual_seed(index)
            noise = sigma * torch.randn(coords.shape[1:], generator=generator).to(coords)
            error = coords.new_zeros(len(coords))
            for shift in (noise, -noise):
                denoised = self.denoise(
                    context=context,
                    trunk_embeddings=embeddings,
                    coords=coords + shift,
                    sigmas=coords.new_full((len(coords),), sigma),
                ).denoised_coords
                aligned, _, _ = weighted_rigid_align(denoised.float(), coords, mask, mask)
                error += ((aligned - coords) ** 2 * mask[..., None]).sum((1, 2)) / 2
            errors.append(error / sigma**2)
        return torch.trapezoid(torch.stack(errors), grid.to(coords), dim=0)

    def load(self, protein: str, run: Run) -> Samples:
        topology, _ = prepare_sampling_inputs(self.system(protein), device=torch.device("cpu"))
        paths = [self.path(protein, run, index) for index in range(run.batches)]
        files = [np.load(path) for path in paths]
        xyz = torch.from_numpy(np.concatenate([file["xyz"] for file in files]))
        energy = None
        if all(energy_path(path).exists() for path in paths):
            energy = np.stack([np.load(energy_path(path))["energy"] for path in paths])
        trajectory = coords_angstrom_to_trajectory(xyz, topology)
        seconds = np.array([float(file["seconds"]) for file in files])
        return Samples(run, trajectory, seconds, energy)


def energy_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.energy.npz")


def save(path: Path, **arrays: Any) -> None:
    """Write under a temporary name first, so an interrupted session leaves no broken file."""
    partial = path.with_name(f"partial-{path.name}")
    np.savez(partial, **arrays)
    partial.rename(path)


def arguments(description: str | None) -> argparse.Namespace:
    """Command line shared by the experiments."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cache", type=Path, help="holds <protein>/emb.pt and meta.json")
    parser.add_argument("out", type=Path, help="samples and result tables go here")
    parser.add_argument("proteins", nargs="*", default=PROTEINS)
    parser.add_argument("--chunk", type=int, default=100, help="lower it if memory runs out")
    parser.add_argument("--energy", action="store_true", help="also compute network energies")
    parser.add_argument("--sample-only", action="store_true", help="skip scoring, for array jobs")
    return parser.parse_args()
