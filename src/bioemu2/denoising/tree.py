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
from functools import lru_cache

import torch

from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.context_parallel.models.score_model import CPTrunkEmbeddings
from bioemu2.denoising import cp_sync
from bioemu2.denoising.augmentation import augment_coordinates
from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.rigid_align import weighted_rigid_align
from bioemu2.model import InferenceModel
from bioemu2.structure import BatchAllAtomStructure

# Settings of the default equilibrium sampler, whose statistics the tree reproduces.
_REFERENCE_NUM_STEPS = 200
_REFERENCE_RHO = 7
_REFERENCE_GAMMA_0 = 0.8
_GAMMA_MIN = 1.0  # (angstrom) no churn at or below this noise level


def tree_widths(
        sigmas: list[float], 
        n_samples: int, 
        levels: list[tuple]
        ) -> list[int]:
    """
    Determines the widths of the tree at each denoising step of a 
    single system batched multidraw denoising process. 
    
    The widths are determined by the number of steps in the EDM 
    schedule and the number of independent draws to be made.
    Widths are calibrated according to churn and step size.
    levels are determined by the number of independent draws to 
    be made by a rule set derived from empirical studies.

    Read about empirical level defaults study in ``docs/batchdraw-sampling.md``.

    Args:
        sigmas: Noise level at the start of each step, in angstroms, decreasing.
        num_samples: Final number of samples, and the upper limit at every step.
        levels: ``(sigma, width)`` pairs with decreasing ``sigma``. ``width`` applies while the
            noise level is above ``sigma``; below the last ``sigma``, all samples are denoised.

    Returns:
        widths: List of integer widths at each denoising step.
    """

    widths = []
    for sigma in sigmas:
        width = next((width for level, width in levels if sigma > level), num_samples)
        widths.append(min(width, n_samples))
    return widths



