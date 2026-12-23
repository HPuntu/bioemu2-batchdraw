"""Tree widths as a step function of noise.

K noise levels split the steps into stages k = 0 ... K. Stage k has W_k trajectories, and the last
stage always has the full batch, W_K = B. The maths is in docs/batchdraw-sampling.md.
"""

SHAPES = ("linear", "quadratic", "exponential")


def staged_widths(shape: str, first: int, batch: int, stages: int) -> tuple[int, ...]:
    """W_0 ... W_{K-1}, growing from ``first`` towards ``batch``."""
    progress = [k / stages for k in range(stages)]
    if shape == "exponential":
        widths = [first * (batch / first) ** s for s in progress]
    else:
        power = {"linear": 1, "quadratic": 2}[shape]
        widths = [first + (batch - first) * s**power for s in progress]
    return tuple(round(width) for width in widths)
