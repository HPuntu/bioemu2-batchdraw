"""Public sampling algorithms."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.context_parallel.models.score_model import CPTrunkEmbeddings
from bioemu2.denoising.edm import edm_sampler
from bioemu2.denoising.steering.edm_fkc import Reheat, WeightUpdate, edm_fkc_sampler
from bioemu2.denoising.steering.edm_steered import edm_steered_sampler
from bioemu2.denoising.steering.feats import Tracker
from bioemu2.denoising.steering.potentials import Potential, get_default_potentials
from bioemu2.denoising.tree import batchdraw_tree_sampler
from bioemu2.model import InferenceModel
from bioemu2.structure import BatchAllAtomStructure


def _validate_edm_scales(step_scale: float, noise_scale: float) -> None:
    if not math.isfinite(step_scale) or step_scale <= 0:
        raise ValueError("step_scale must be finite and positive.")
    if not math.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be finite and nonnegative.")


@dataclass(kw_only=True)
class Sampler(ABC):
    """Sampling algorithm driving ``InferenceModel.denoise``.

    Steering samplers add a ``potentials`` field; ``EDMSampler`` has none.
    Their calls accept an optional caller-owned ``tracker`` for diagnostics.
    Steered samplers register their own metric keys and shapes; the caller
    configures output paths and batch-specific filenames. EDM ignores the tracker.
    """

    num_steps: int

    @abstractmethod
    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure: ...


@dataclass(kw_only=True)
class EDMSampler(Sampler):
    """Unsteered EDM sampler backed by ``edm_sampler``."""

    num_steps: int = 200
    step_scale: float = 1.0
    noise_scale: float = 1.0

    def __post_init__(self) -> None:
        _validate_edm_scales(self.step_scale, self.noise_scale)

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        return edm_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            **vars(self),
        )


@dataclass(kw_only=True)
class GuidedFKSampler(Sampler):
    """FK particle resampling + gradient guidance, backed by ``edm_steered_sampler``.

    See ``docs/steering.md`` for more information.

    The resampling population is the current sampling batch (``batch_size``),
    optionally split into independent groups of ``resampling_group_size``.

    Args:
        potentials: Steering potentials. Defaults to the physicality potential
            set. An explicit sequence replaces that set; an empty sequence disables
            potentials.
        resampling_group_size: Particles per independent resampling group;
            ``None`` resamples the whole batch as one group.
        resampling_interval: Steps between systematic resamples. ``None``
            disables both FK weight computation and resampling (guidance only).
        num_gd_steps: Gradient-descent guidance steps on ``x0_hat`` per denoising step.
    """

    num_steps: int = 200
    step_scale: float = 1.0
    noise_scale: float = 1.0
    potentials: Sequence[Potential] = field(default_factory=get_default_potentials)
    resampling_interval: int | None = 3
    resampling_group_size: int | None = None
    fk_lambda: float = 4.0
    num_gd_steps: int = 20

    def __post_init__(self) -> None:
        _validate_edm_scales(self.step_scale, self.noise_scale)

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        return edm_steered_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            tracker=tracker,
            **vars(self),
        )


@dataclass(kw_only=True)
class FKCSampler(Sampler):
    """Feynman-Kac corrector sampler backed by ``edm_fkc_sampler``.

    See ``docs/steering.md`` for more information.

    The resampling population is the current sampling batch (``batch_size``),
    optionally split into independent groups of ``resampling_group_size``.

    Args:
        potentials: Steering potentials. Defaults to the physicality potential
            set. An explicit sequence replaces that set; an empty sequence disables
            potentials.
        resampling_group_size: Particles per independent resampling group;
            ``None`` resamples the whole batch as one group.
        resampling_interval: Steps between systematic resamples.
        ess_threshold: Effective-sample-size fraction that triggers a resample.
    """

    num_steps: int = 200
    potentials: Sequence[Potential] = field(default_factory=get_default_potentials)
    resampling_interval: int | None = None
    resampling_group_size: int | None = None
    ess_threshold: float | None = 0.9
    weight_update: WeightUpdate = "guidance"
    beta_power: float = 4.0
    reheat: Reheat = "sigma"
    gamma_0: float = 0.8
    gamma_min: float = 0.0

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        if isinstance(trunk_embeddings, CPTrunkEmbeddings):
            raise NotImplementedError("CP FKC integration is not implemented yet.")
        return edm_fkc_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            tracker=tracker,
            **vars(self),
        )


@dataclass(kw_only=True)
class BatchDrawTreeSampler(Sampler):
    """
    Equilibrium-only sampler for fast batch sampling of
    multiple independent(ish) draws of a single system using
    a tree-based approach to reduce the number of score model
    evaluations.

    At high noise only a few copied independent draws are needed
    to capture the diversity of the posterior distribution. As
    denoiser schedules progress to lower noise, the number of
    score evaluations are increased. The number of independent draws is
    determined by a rule set derived from empirical studies.

    See ``docs/batchdraw-sampling.md`` for more information.

    Overall speed ups from this reduced number of score
    evaluations can be 6-7x faster depending on batch size.

    Args:
        num_steps: Denoising steps from pure noise.
        levels: ``(sigma, width)`` pairs with decreasing noise level ``sigma`` in angstroms:
            ``width`` trajectories are denoised above ``sigma``, and all samples below the last one.
        rho: Schedule exponent; lower values spend more steps at high noise.
    """

    num_steps: int = 64  # empirically verified
    rho: int = 5
    gamma_0: float = 0.8
    step_scale: float = 1.0

    # LEVELS
    # ---------
    # below values are empirically derived levels for 64-step EDM schedule with rho=5
    # finetune parameters here for different number of steps or different rho values
    levels: tuple[tuple[float, int], ...] = ((100.0, 32), (20.0, 80))
    # ---------
    sigmas: tuple[float, ...] | None = None  # overrides num_steps and rho; ends in 0

    def __post_init__(self) -> None:
        if self.sigmas is not None and (self.sigmas[-1] != 0 or any(a <= b for a, b in zip(self.sigmas, self.sigmas[1:]))):
            raise ValueError("sigmas must decrease and end in 0.")
        sigmas = [sigma for sigma, _ in self.levels]
        widths = [width for _, width in self.levels]
        if sigmas != sorted(sigmas, reverse=True) or widths != sorted(widths):
            raise ValueError("levels must have decreasing sigma and non-decreasing width.")
        if any(width < 1 for width in widths):
            raise ValueError("Every tree width must be at least 1.")
        if sigmas and sigmas[-1] < 2.0:
            # Copies separate only through churn, which stops at 1 angstrom.
            raise ValueError("The last level must be at 2 angstroms or above.")

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        return batchdraw_tree_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            **vars(self),
        )


__all__ = ["EDMSampler", "FKCSampler", "GuidedFKSampler", "Sampler", "BatchDrawTreeSampler"]
