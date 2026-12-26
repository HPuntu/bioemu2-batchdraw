"""
Batched inference speedup using tree-based denoising for
multiple independent equilibrium sampling draws of a single
system. This module contains functions for sampling from a score
model using the EDM schedule and Heun sampler of Karras et al.
(2022) but with a tree-based approach to reduce the number of
score model evaluations.

Implemented by Hew Phipps (hew.phipps@stats.ox.ac.uk)
Pull request (dd/mm/yyyy)
"""

import math 
import torch

from bioemu2.denoising import cp_sync
from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.augmentation import augment_coordinates
from bioemu2.denoising.rigid_align import weighted_rigid_align
from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.context_parallel.models.score_model import CPTrunkEmbeddings
from bioemu2.model import InferenceModel
from bioemu2.structure import BatchAllAtomStructure

_GAMMA_MIN = 1.0  # angstrom; no churn at or below this noise level


def tree_widths(
    sigmas: list[float], n_samples: int, levels: tuple[tuple[float, int], ...]
) -> list[int]:
    """
    Determines the widths of the tree (number of parallel
    denoising trajectories) at each denoising step of a
    single system batched multidraw denoising process.

    The widths are determined by the number of steps in the EDM
    schedule and the number of independent draws to be made.
    levels are determined by the number of independent draws to
    be made by a rule set derived from empirical studies.

    Read about empirical level defaults study in ``docs/batchdraw-sampling.md``.

    Args:
        sigmas: Noise level at the start of each step, in angstroms,
                decreasing.
        n_samples: Final number of samples, and the upper limit at
                     every step.
        levels: ``(sigma, width)`` pairs with decreasing ``sigma``.
                ``width`` applies while the noise level is above
                ``sigma``; below the last ``sigma``, all samples are
                denoised.

    Returns:
        widths: List of integer widths at each denoising step.
    """

    widths = []
    for sigma in sigmas:
        width = next((width for level, width in levels if sigma > level), n_samples)
        widths.append(min(width, n_samples))
    return widths


def batchdraw_tree_sampler(
    *,
    batch: BatchAllAtomStructure,
    score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
    trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
    multiplicity: int, # number of independent draws (samples)
    num_steps: int,
    rho: int,
    levels: tuple[tuple[float, int], ...],
    gamma_0: float,
    step_scale: float,
    sigmas: tuple[float, ...] | None = None,
) -> BatchAllAtomStructure:

    if batch.coords.shape[0] != 1: # only run for single system batch inference
        raise NotImplementedError("batchdraw_tree_sampler takes one structure per call.")

    context = score_model.compute_static_context(batch, trunk_embeddings, multiplicity)
    if context.is_dynamics_conditioned is not None and bool(context.is_dynamics_conditioned.any()):
        # equilibrium sampling only
        raise NotImplementedError("The tree sampler supports equilibrium sampling only.")
    device = batch.coords.device

    # initialise the sampler's noise schedule
    schedule = score_model.edm_schedule
    if sigmas is None:
        sigmas = edm_sample_schedule(
            num_steps,
            device=device,
            sigma_min=schedule.sigma_min,
            sigma_max=schedule.sigma_max,
            sigma_data=schedule.sigma_data,
            rho=rho,
        ).tolist()

    # determine the widths (multiplicity) of the tree at each step
    widths = tree_widths(sigmas[:-1], multiplicity, levels)
    assert len(widths) == len(sigmas) - 1, "Widths must be one less than sigmas."
    assert widths[-1] == multiplicity, "Final width must equal multiplicity."
    for i in range(1, len(widths)): # duplicates gaurd
        if widths[i] > widths[i - 1] and sigmas[i + 1] <= _GAMMA_MIN:
            raise ValueError("Too few steps: copied trajectories would not separate.")

    # start
    num_atoms = batch.coords.shape[1]
    coords = sigmas[0] * cp_sync.randn(
        (widths[0], num_atoms, 3), device=device, dtype=batch.coords.dtype
    )

    for sigma_tm, sigma_t, width in zip(sigmas[:-1], sigmas[1:], widths):

        # 1. widen the tree: copy trajectories in turn until there are `width` of them
        if width > coords.shape[0]:
            coords = coords[torch.arange(width, device=device) % coords.shape[0]]
        atom_mask = batch.atom_mask.expand(width, -1)
        
        # Standard EDM routine (from edm.py)
        # ----------------------------------
        # 2. randomly rotate and translate each trajectory
        rotation, translation = cp_sync.random_augmentation(
            width, device=device, dtype=coords.dtype
        )
        coords = augment_coordinates(coords, rotation, translation, atom_mask)

        # 3. churn: add fresh noise, which is what separates the copies
        t_hat = sigma_tm * (1 + gamma_0) if sigma_t > _GAMMA_MIN else sigma_tm
        noise_std = math.sqrt(t_hat**2 - sigma_tm**2)
        noisy = coords + noise_std * cp_sync.randn(tuple(coords.shape), device=device)

        # 4. predict the clean structures
        with torch.no_grad():
            denoised = score_model.denoise(
                context=context,
                trunk_embeddings=trunk_embeddings,
                coords=noisy,
                sigmas=torch.full((width,), t_hat, device=device),
            ).denoised_coords

        # 5. align the noisy structures to the predictions
        with torch.autocast("cuda", enabled=False):
            aligned, _, _ = weighted_rigid_align(
                noisy.float(), denoised.float(), atom_mask.float(), atom_mask.float()
            )
        noisy = aligned.to(denoised)

        # 6. step down from t_hat to sigma_t
        coords = noisy + step_scale * (sigma_t - t_hat) * (noisy - denoised) / t_hat
        
    return batch.replace(coords=coords)